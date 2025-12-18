#include <vector>
#include <random>
#include <chrono>

#include <iostream>
#include <ctime>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <errno.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>

#include <assert.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>

#include "curand_kernel.h"
#include "ed25519.h"
#include "fixedint.h"
#include "gpu_common.h"
#include "gpu_ctx.h"

#include "keypair.cu"
#include "sc.cu"
#include "fe.cu"
#include "ge.cu"
#include "sha512.cu"
#include "../config.h"

/* -- Types ----------------------------------------------------------------- */

// Maximum keypairs we can store per iteration (per GPU)
#define MAX_KEYPAIRS_PER_ITERATION 32768

// Maximum GPU threads we support (for secure seed allocation)
#define MAX_GPU_THREADS 65536

// Structure to hold a found keypair
typedef struct {
	unsigned char seed[32];
	unsigned char pubkey[32];
	char address[64];  // Base58 address (null-terminated)
	int valid;         // Flag to indicate if this slot is used
} found_keypair_t;

typedef struct {
	// CUDA Random States (kept for compatibility, but not used for key generation)
	curandState*    states[8];
	// Device memory for found keypairs (per GPU)
	found_keypair_t* dev_keypairs[8];
	// Device memory for keypair count (per GPU)
	int* dev_keypair_count[8];
	// Device memory for secure seeds (per GPU) - 32 bytes per thread
	unsigned char* dev_secure_seeds[8];
	// Number of threads per GPU
	int threads_per_gpu[8];
} config;

// Output directory for keypair files
static const char* OUTPUT_DIR = "keypairs";

/* -- Prototypes, Because C++ ----------------------------------------------- */

void            vanity_setup(config& vanity);
void            vanity_run(config& vanity);
void            vanity_cleanup(config& vanity);
void __global__ vanity_init(unsigned long long int* seed, curandState* state);
void __global__ vanity_scan_secure(unsigned char* secure_seeds, int* keys_found, int* gpu,
                                   int* execution_count, found_keypair_t* keypairs,
                                   int* keypair_count, unsigned long long iteration);
bool __device__ b58enc(char* b58, size_t* b58sz, uint8_t* data, size_t binsz);

// Helper functions for file output
bool create_output_directory();
bool write_keypair_to_file(const found_keypair_t* keypair);

// Cryptographically secure entropy from OS
bool get_secure_entropy(unsigned char* buffer, size_t size);

// CUDA error checking macro
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

/* -- Entry Point ----------------------------------------------------------- */

int main(int argc, char const* argv[]) {
	ed25519_set_verbose(true);

	// Create output directory
	if (!create_output_directory()) {
		fprintf(stderr, "Failed to create output directory: %s\n", OUTPUT_DIR);
		return EXIT_FAILURE;
	}
	printf("Keypairs will be saved to: %s/\n", OUTPUT_DIR);

	config vanity;
	vanity_setup(vanity);
	vanity_run(vanity);
	vanity_cleanup(vanity);

	return EXIT_SUCCESS;
}

// SMITH
std::string getTimeStr(){
    std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::string s(30, '\0');
    std::strftime(&s[0], s.size(), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
    return s;
}

// SMITH - safe? who knows
unsigned long long int makeSeed() {
    unsigned long long int seed = 0;
    char *pseed = (char *)&seed;

    std::random_device rd;

    for(unsigned int b=0; b<sizeof(seed); b++) {
      auto r = rd();
      char *entropy = (char *)&r;
      pseed[b] = entropy[0];
    }

    return seed;
}

/* -- File Output Functions ------------------------------------------------- */

bool create_output_directory() {
    struct stat st = {0};
    if (stat(OUTPUT_DIR, &st) == -1) {
        if (mkdir(OUTPUT_DIR, 0755) != 0) {
            perror("mkdir");
            return false;
        }
    }
    return true;
}

bool write_keypair_to_file(const found_keypair_t* keypair) {
    // Build filename: keypairs/[address].json
    std::string filename = std::string(OUTPUT_DIR) + "/" + std::string(keypair->address) + ".json";

    std::ofstream file(filename);
    if (!file.is_open()) {
        fprintf(stderr, "Failed to open file for writing: %s\n", filename.c_str());
        return false;
    }

    // Write JSON array format [seed bytes..., pubkey bytes...]
    // This is the standard Solana keypair format (64 bytes total)
    file << "[";
    for (int i = 0; i < 32; i++) {
        file << (int)keypair->seed[i];
        file << ",";
    }
    for (int i = 0; i < 32; i++) {
        file << (int)keypair->pubkey[i];
        if (i < 31) file << ",";
    }
    file << "]" << std::endl;

    file.close();

    printf("Saved keypair to: %s\n", filename.c_str());
    return true;
}

/* -- Cryptographically Secure Entropy -------------------------------------- */

bool get_secure_entropy(unsigned char* buffer, size_t size) {
    // Use /dev/urandom for cryptographically secure random bytes
    // /dev/urandom is suitable for cryptographic use on modern Linux systems
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) {
        perror("Failed to open /dev/urandom");
        return false;
    }

    size_t total_read = 0;
    while (total_read < size) {
        ssize_t bytes_read = read(fd, buffer + total_read, size - total_read);
        if (bytes_read < 0) {
            perror("Failed to read from /dev/urandom");
            close(fd);
            return false;
        }
        if (bytes_read == 0) {
            fprintf(stderr, "Unexpected EOF from /dev/urandom\n");
            close(fd);
            return false;
        }
        total_read += bytes_read;
    }

    close(fd);
    return true;
}

// Generate unique secure seeds for each GPU thread
// Each thread gets: SHA512(master_seed || thread_id || gpu_id)[:32]
bool generate_thread_seeds(unsigned char* seeds, int num_threads, int gpu_id) {
    // Get 64 bytes of entropy for master seed (extra entropy for security margin)
    unsigned char master_seed[64];
    if (!get_secure_entropy(master_seed, 64)) {
        return false;
    }

    printf("GPU %d: Generating %d secure seeds from /dev/urandom entropy\n", gpu_id, num_threads);

    // For each thread, derive a unique seed using SHA512
    for (int t = 0; t < num_threads; t++) {
        // Build input: master_seed (64) || thread_id (4) || gpu_id (4)
        unsigned char input[72];
        memcpy(input, master_seed, 64);
        input[64] = (t >> 0) & 0xFF;
        input[65] = (t >> 8) & 0xFF;
        input[66] = (t >> 16) & 0xFF;
        input[67] = (t >> 24) & 0xFF;
        input[68] = (gpu_id >> 0) & 0xFF;
        input[69] = (gpu_id >> 8) & 0xFF;
        input[70] = (gpu_id >> 16) & 0xFF;
        input[71] = (gpu_id >> 24) & 0xFF;

        // SHA512 and take first 32 bytes
        unsigned char hash[64];
        sha512_context ctx;
        sha512_init(&ctx);
        sha512_update(&ctx, input, 72);
        sha512_final(&ctx, hash);

        memcpy(seeds + (t * 32), hash, 32);
    }

    // Securely clear master seed from memory
    memset(master_seed, 0, 64);

    return true;
}

/* -- Vanity Step Functions ------------------------------------------------- */

void vanity_setup(config &vanity) {
	printf("GPU: Initializing Memory\n");
	printf("*** SECURE MODE: Using /dev/urandom for cryptographic entropy ***\n");
	int gpuCount = 0;
	CUDA_CHECK(cudaGetDeviceCount(&gpuCount));

	if (gpuCount == 0) {
		fprintf(stderr, "No CUDA-capable GPUs found!\n");
		exit(EXIT_FAILURE);
	}

	if (gpuCount > 8) {
		printf("Warning: More than 8 GPUs detected, using only first 8\n");
		gpuCount = 8;
	}

	// Initialize config
	for (int i = 0; i < 8; i++) {
		vanity.states[i] = nullptr;
		vanity.dev_keypairs[i] = nullptr;
		vanity.dev_keypair_count[i] = nullptr;
		vanity.dev_secure_seeds[i] = nullptr;
		vanity.threads_per_gpu[i] = 0;
	}

	// Setup each GPU
	for (int i = 0; i < gpuCount; ++i) {
		CUDA_CHECK(cudaSetDevice(i));

		// Fetch Device Properties
		cudaDeviceProp device;
		CUDA_CHECK(cudaGetDeviceProperties(&device, i));

		// Calculate Occupancy using the secure kernel
		int blockSize       = 0,
		    minGridSize     = 0,
		    maxActiveBlocks = 0;
		CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, vanity_scan_secure, 0, 0));
		CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxActiveBlocks, vanity_scan_secure, blockSize, 0));

		int numThreads = maxActiveBlocks * blockSize * device.multiProcessorCount;
		if (numThreads > MAX_GPU_THREADS) {
			numThreads = MAX_GPU_THREADS;
		}
		vanity.threads_per_gpu[i] = numThreads;

		// Output Device Details
		printf("GPU: %d (%s) -- Threads: %d, Blocks: %d, BlockSize: %d\n",
			i,
			device.name,
			numThreads,
			maxActiveBlocks * device.multiProcessorCount,
			blockSize
		);
		printf("     W: %d, P: %d, TPB: %d\n",
			device.warpSize,
			device.multiProcessorCount,
			device.maxThreadsPerBlock
		);

		// Allocate device memory for secure seeds (32 bytes per thread)
		CUDA_CHECK(cudaMalloc((void**)&(vanity.dev_secure_seeds[i]), numThreads * 32));

		// Allocate device memory for storing found keypairs
		CUDA_CHECK(cudaMalloc((void**)&(vanity.dev_keypairs[i]), MAX_KEYPAIRS_PER_ITERATION * sizeof(found_keypair_t)));
		CUDA_CHECK(cudaMalloc((void**)&(vanity.dev_keypair_count[i]), sizeof(int)));

		CUDA_CHECK(cudaDeviceSynchronize());
	}

	printf("END: Initializing Memory\n");
}

void vanity_cleanup(config &vanity) {
	printf("Cleaning up GPU memory...\n");
	int gpuCount = 0;
	cudaGetDeviceCount(&gpuCount);
	if (gpuCount > 8) gpuCount = 8;

	for (int i = 0; i < gpuCount; ++i) {
		cudaSetDevice(i);
		if (vanity.states[i]) cudaFree(vanity.states[i]);
		if (vanity.dev_keypairs[i]) cudaFree(vanity.dev_keypairs[i]);
		if (vanity.dev_keypair_count[i]) cudaFree(vanity.dev_keypair_count[i]);
		if (vanity.dev_secure_seeds[i]) cudaFree(vanity.dev_secure_seeds[i]);
	}
	printf("Cleanup complete.\n");
}

void vanity_run(config &vanity) {
	int gpuCount = 0;
	CUDA_CHECK(cudaGetDeviceCount(&gpuCount));
	if (gpuCount > 8) gpuCount = 8;

	unsigned long long int  executions_total = 0;
	unsigned long long int  executions_this_iteration;
	int  executions_this_gpu;
        int* dev_executions_this_gpu[8];
	int* dev_g[8];
	unsigned long long* dev_iteration[8];

        int  keys_found_total = 0;
        int  keys_found_this_iteration;
        int* dev_keys_found[8];

	// Host buffer for copying keypairs from device
	found_keypair_t* host_keypairs = (found_keypair_t*)malloc(MAX_KEYPAIRS_PER_ITERATION * sizeof(found_keypair_t));
	if (!host_keypairs) {
		fprintf(stderr, "Failed to allocate host keypair buffer\n");
		exit(EXIT_FAILURE);
	}

	// Host buffers for secure seeds (one per GPU)
	unsigned char* host_seeds[8] = {nullptr};
	for (int g = 0; g < gpuCount; ++g) {
		host_seeds[g] = (unsigned char*)malloc(vanity.threads_per_gpu[g] * 32);
		if (!host_seeds[g]) {
			fprintf(stderr, "Failed to allocate host seed buffer for GPU %d\n", g);
			exit(EXIT_FAILURE);
		}
	}

	// Allocate per-GPU device memory once (outside the loop for stability)
	for (int g = 0; g < gpuCount; ++g) {
		CUDA_CHECK(cudaSetDevice(g));
		CUDA_CHECK(cudaMalloc((void**)&dev_g[g], sizeof(int)));
		CUDA_CHECK(cudaMemcpy(dev_g[g], &g, sizeof(int), cudaMemcpyHostToDevice));
		CUDA_CHECK(cudaMalloc((void**)&dev_keys_found[g], sizeof(int)));
		CUDA_CHECK(cudaMalloc((void**)&dev_executions_this_gpu[g], sizeof(int)));
		CUDA_CHECK(cudaMalloc((void**)&dev_iteration[g], sizeof(unsigned long long)));
	}

	for (unsigned long long i = 0; i < MAX_ITERATIONS; ++i) {
		auto start  = std::chrono::high_resolution_clock::now();

                executions_this_iteration=0;

		// Generate fresh secure seeds for each iteration
		for (int g = 0; g < gpuCount; ++g) {
			if (!generate_thread_seeds(host_seeds[g], vanity.threads_per_gpu[g], g)) {
				fprintf(stderr, "Failed to generate secure seeds for GPU %d\n", g);
				exit(EXIT_FAILURE);
			}
		}

		// Reset counters and launch kernels on all GPUs
		for (int g = 0; g < gpuCount; ++g) {
			CUDA_CHECK(cudaSetDevice(g));

			// Calculate grid dimensions
			int blockSize       = 0,
			    minGridSize     = 0,
			    maxActiveBlocks = 0;
			CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, vanity_scan_secure, 0, 0));
			CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxActiveBlocks, vanity_scan_secure, blockSize, 0));

			cudaDeviceProp device;
			CUDA_CHECK(cudaGetDeviceProperties(&device, g));
			int numBlocks = maxActiveBlocks * device.multiProcessorCount;

			// Copy secure seeds to device
			CUDA_CHECK(cudaMemcpy(vanity.dev_secure_seeds[g], host_seeds[g],
				vanity.threads_per_gpu[g] * 32, cudaMemcpyHostToDevice));

			// Reset counters for this iteration
			int zero = 0;
			CUDA_CHECK(cudaMemcpy(dev_keys_found[g], &zero, sizeof(int), cudaMemcpyHostToDevice));
			CUDA_CHECK(cudaMemcpy(dev_executions_this_gpu[g], &zero, sizeof(int), cudaMemcpyHostToDevice));
			CUDA_CHECK(cudaMemcpy(vanity.dev_keypair_count[g], &zero, sizeof(int), cudaMemcpyHostToDevice));
			CUDA_CHECK(cudaMemcpy(dev_iteration[g], &i, sizeof(unsigned long long), cudaMemcpyHostToDevice));

			// Clear keypair buffer
			CUDA_CHECK(cudaMemset(vanity.dev_keypairs[g], 0, MAX_KEYPAIRS_PER_ITERATION * sizeof(found_keypair_t)));

			vanity_scan_secure<<<numBlocks, blockSize>>>(
				vanity.dev_secure_seeds[g],
				dev_keys_found[g],
				dev_g[g],
				dev_executions_this_gpu[g],
				vanity.dev_keypairs[g],
				vanity.dev_keypair_count[g],
				i
			);
		}

		// Synchronize all GPUs
		for (int g = 0; g < gpuCount; ++g) {
			CUDA_CHECK(cudaSetDevice(g));
			CUDA_CHECK(cudaDeviceSynchronize());
		}
		auto finish = std::chrono::high_resolution_clock::now();

		// Collect results from all GPUs
		for (int g = 0; g < gpuCount; ++g) {
			CUDA_CHECK(cudaSetDevice(g));

			// Get keys found count
			CUDA_CHECK(cudaMemcpy(&keys_found_this_iteration, dev_keys_found[g], sizeof(int), cudaMemcpyDeviceToHost));
			keys_found_total += keys_found_this_iteration;

			// Get execution count
			CUDA_CHECK(cudaMemcpy(&executions_this_gpu, dev_executions_this_gpu[g], sizeof(int), cudaMemcpyDeviceToHost));
			executions_this_iteration += executions_this_gpu * ATTEMPTS_PER_EXECUTION;
			executions_total += executions_this_gpu * ATTEMPTS_PER_EXECUTION;

			// Get keypair count and copy keypairs to host
			int keypair_count = 0;
			CUDA_CHECK(cudaMemcpy(&keypair_count, vanity.dev_keypair_count[g], sizeof(int), cudaMemcpyDeviceToHost));

			if (keypair_count > 0) {
				if (keypair_count > MAX_KEYPAIRS_PER_ITERATION) {
					keypair_count = MAX_KEYPAIRS_PER_ITERATION;
				}

				CUDA_CHECK(cudaMemcpy(host_keypairs, vanity.dev_keypairs[g],
					keypair_count * sizeof(found_keypair_t), cudaMemcpyDeviceToHost));

				// Write each keypair to a file
				for (int k = 0; k < keypair_count; ++k) {
					if (host_keypairs[k].valid) {
						write_keypair_to_file(&host_keypairs[k]);
					}
				}
			}
		}

		// Print out performance Summary
		std::chrono::duration<double> elapsed = finish - start;
		printf("%s Iteration %llu Attempts: %llu in %f at %fcps - Total Attempts %llu - keys found %d\n",
			getTimeStr().c_str(),
			i+1,
			executions_this_iteration,
			elapsed.count(),
			executions_this_iteration / elapsed.count(),
			executions_total,
			keys_found_total
		);

                if ( keys_found_total >= STOP_AFTER_KEYS_FOUND ) {
                	printf("Enough keys found, Done!\n");
			break;
		}
	}

	// Cleanup per-iteration allocations
	for (int g = 0; g < gpuCount; ++g) {
		cudaSetDevice(g);
		cudaFree(dev_g[g]);
		cudaFree(dev_keys_found[g]);
		cudaFree(dev_executions_this_gpu[g]);
		cudaFree(dev_iteration[g]);
		if (host_seeds[g]) {
			// Securely clear seeds from memory before freeing
			memset(host_seeds[g], 0, vanity.threads_per_gpu[g] * 32);
			free(host_seeds[g]);
		}
	}
	free(host_keypairs);

	printf("Iterations complete, Done!\n");
}

/* -- CUDA Vanity Functions ------------------------------------------------- */

void __global__ vanity_init(unsigned long long int* rseed, curandState* state) {
	int id = threadIdx.x + (blockIdx.x * blockDim.x);  
	curand_init(*rseed + id, id, 0, &state[id]);
}

void __global__ vanity_scan(curandState* state, int* keys_found, int* gpu, int* exec_count,
                            found_keypair_t* keypairs, int* keypair_count) {
	int id = threadIdx.x + (blockIdx.x * blockDim.x);

        atomicAdd(exec_count, 1);

	// SMITH - should really be passed in, but hey ho
    	int prefix_letter_counts[MAX_PATTERNS];
    	for (unsigned int n = 0; n < sizeof(prefixes) / sizeof(prefixes[0]); ++n) {
        	if ( MAX_PATTERNS == n ) {
            		printf("NEVER SPEAK TO ME OR MY SON AGAIN");
            		return;
        	}
        	int letter_count = 0;
        	for(; prefixes[n][letter_count]!=0; letter_count++);
        	prefix_letter_counts[n] = letter_count;
    	}

	// Local Kernel State
	ge_p3 A;
	curandState localState     = state[id];
	unsigned char seed[32]     = {0};
	unsigned char publick[32]  = {0};
	unsigned char privatek[64] = {0};
	char key[256]              = {0};
	//char pkey[256]             = {0};

	// Start from an Initial Random Seed (Slow)
	// NOTE: Insecure random number generator, do not use keys generator by
	// this program in live.
	// SMITH: localState should be entropy random now
	for (int i = 0; i < 32; ++i) {
		float random    = curand_uniform(&localState);
		uint8_t keybyte = (uint8_t)(random * 255);
		seed[i]         = keybyte;
	}

	// Generate Random Key Data
	sha512_context md;

	// I've unrolled all the MD5 calls and special cased them to 32 byte
	// inputs, which eliminates a lot of branching. This is a pretty poor
	// way to optimize GPU code though.
	//
	// A better approach would be to split this application into two
	// different kernels, one that is warp-efficient for SHA512 generation,
	// and another that is warp efficient for bignum division to more
	// efficiently scan for prefixes. Right now bs58enc cuts performance
	// from 16M keys on my machine per second to 4M.
	for (int attempts = 0; attempts < ATTEMPTS_PER_EXECUTION; ++attempts) {
		// sha512_init Inlined
		md.curlen   = 0;
		md.length   = 0;
		md.state[0] = UINT64_C(0x6a09e667f3bcc908);
		md.state[1] = UINT64_C(0xbb67ae8584caa73b);
		md.state[2] = UINT64_C(0x3c6ef372fe94f82b);
		md.state[3] = UINT64_C(0xa54ff53a5f1d36f1);
		md.state[4] = UINT64_C(0x510e527fade682d1);
		md.state[5] = UINT64_C(0x9b05688c2b3e6c1f);
		md.state[6] = UINT64_C(0x1f83d9abfb41bd6b);
		md.state[7] = UINT64_C(0x5be0cd19137e2179);

		// sha512_update inlined
		// 
		// All `if` statements from this function are eliminated if we
		// will only ever hash a 32 byte seed input. So inlining this
		// has a drastic speed improvement on GPUs.
		//
		// This means:
		//   * Normally we iterate for each 128 bytes of input, but we are always < 128. So no iteration.
		//   * We can eliminate a MIN(inlen, (128 - md.curlen)) comparison, specialize to 32, branch prediction improvement.
		//   * We can eliminate the in/inlen tracking as we will never subtract while under 128
		//   * As a result, the only thing update does is copy the bytes into the buffer.
		const unsigned char *in = seed;
		for (size_t i = 0; i < 32; i++) {
			md.buf[i + md.curlen] = in[i];
		}
		md.curlen += 32;


		// sha512_final inlined
		// 
		// As update was effectively elimiated, the only time we do
		// sha512_compress now is in the finalize function. We can also
		// optimize this:
		//
		// This means:
		//   * We don't need to care about the curlen > 112 check. Eliminating a branch.
		//   * We only need to run one round of sha512_compress, so we can inline it entirely as we don't need to unroll.
		md.length += md.curlen * UINT64_C(8);
		md.buf[md.curlen++] = (unsigned char)0x80;

		while (md.curlen < 120) {
			md.buf[md.curlen++] = (unsigned char)0;
		}

		STORE64H(md.length, md.buf+120);

		// Inline sha512_compress
		uint64_t S[8], W[80], t0, t1;
		int i;

		/* Copy state into S */
		for (i = 0; i < 8; i++) {
			S[i] = md.state[i];
		}

		/* Copy the state into 1024-bits into W[0..15] */
		for (i = 0; i < 16; i++) {
			LOAD64H(W[i], md.buf + (8*i));
		}

		/* Fill W[16..79] */
		for (i = 16; i < 80; i++) {
			W[i] = Gamma1(W[i - 2]) + W[i - 7] + Gamma0(W[i - 15]) + W[i - 16];
		}

		/* Compress */
		#define RND(a,b,c,d,e,f,g,h,i) \
		t0 = h + Sigma1(e) + Ch(e, f, g) + K[i] + W[i]; \
		t1 = Sigma0(a) + Maj(a, b, c);\
		d += t0; \
		h  = t0 + t1;

		for (i = 0; i < 80; i += 8) {
			RND(S[0],S[1],S[2],S[3],S[4],S[5],S[6],S[7],i+0);
			RND(S[7],S[0],S[1],S[2],S[3],S[4],S[5],S[6],i+1);
			RND(S[6],S[7],S[0],S[1],S[2],S[3],S[4],S[5],i+2);
			RND(S[5],S[6],S[7],S[0],S[1],S[2],S[3],S[4],i+3);
			RND(S[4],S[5],S[6],S[7],S[0],S[1],S[2],S[3],i+4);
			RND(S[3],S[4],S[5],S[6],S[7],S[0],S[1],S[2],i+5);
			RND(S[2],S[3],S[4],S[5],S[6],S[7],S[0],S[1],i+6);
			RND(S[1],S[2],S[3],S[4],S[5],S[6],S[7],S[0],i+7);
		}

		#undef RND

		/* Feedback */
		for (i = 0; i < 8; i++) {
			md.state[i] = md.state[i] + S[i];
		}

		// We can now output our finalized bytes into the output buffer.
		for (i = 0; i < 8; i++) {
			STORE64H(md.state[i], privatek+(8*i));
		}

		// Code Until here runs at 87_000_000H/s.

		// ed25519 Hash Clamping
		privatek[0]  &= 248;
		privatek[31] &= 63;
		privatek[31] |= 64;

		// ed25519 curve multiplication to extract a public key.
		ge_scalarmult_base(&A, privatek);
		ge_p3_tobytes(publick, &A);

		// Code Until here runs at 87_000_000H/s still!

		size_t keysize = 256;
		b58enc(key, &keysize, publick, 32);

		// Code Until here runs at 22_000_000H/s. b58enc badly needs optimization.

		// We don't have access to strncmp/strlen here, I don't know
		// what the efficient way of doing this on a GPU is, so I'll
		// start with a dumb loop. There seem to be implementations out
		// there of bignunm division done in parallel as a CUDA kernel
		// so it might make sense to write a new parallel kernel to do
		// this.

                for (int i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i) {

                        for (int j = 0; j<prefix_letter_counts[i]; ++j) {

				// it doesn't match this prefix, no need to continue
				if ( !(prefixes[i][j] == '?') && !(prefixes[i][j] == key[j]) ) {
					break;
				}

                                // we got to the end of the prefix pattern, it matched!
                                if ( j == ( prefix_letter_counts[i] - 1) ) {
                                        atomicAdd(keys_found, 1);

					// Get a slot in the keypair buffer using atomic increment
					int slot = atomicAdd(keypair_count, 1);

					// Only store if we have room in the buffer
					if (slot < MAX_KEYPAIRS_PER_ITERATION) {
						// Copy seed (32 bytes)
						for (int n = 0; n < 32; n++) {
							keypairs[slot].seed[n] = seed[n];
						}
						// Copy public key (32 bytes)
						for (int n = 0; n < 32; n++) {
							keypairs[slot].pubkey[n] = publick[n];
						}
						// Copy base58 address
						for (int n = 0; n < 64 && key[n] != '\0'; n++) {
							keypairs[slot].address[n] = key[n];
							if (n < 63) keypairs[slot].address[n+1] = '\0';
						}
						keypairs[slot].valid = 1;
					}

					// Still print for visibility during runtime
                                        printf("GPU %d MATCH %s - ", *gpu, key);
                                        for(int n=0; n<sizeof(seed); n++) {
						printf("%02x",(unsigned char)seed[n]);
					}
					printf("\n");

                                        break;
				}

                        }
		}

		// Code Until here runs at 22_000_000H/s. So the above is fast enough.

		// Increment Seed.
		// NOTE: This is horrifically insecure. Please don't use these
		// keys on live. This increment is just so we don't have to
		// invoke the CUDA random number generator for each hash to
		// boost performance a little. Easy key generation, awful
		// security.
		for (int i = 0; i < 32; ++i) {
			if (seed[i] == 255) {
				seed[i]  = 0;
			} else {
				seed[i] += 1;
				break;
			}
		}
	}

	// Copy Random State so that future calls of this kernel/thread/block
	// don't repeat their sequences.
	state[id] = localState;
}

/* -- Secure Kernel: Uses cryptographic entropy from host ------------------- */

void __global__ vanity_scan_secure(unsigned char* secure_seeds, int* keys_found, int* gpu,
                                   int* exec_count, found_keypair_t* keypairs,
                                   int* keypair_count, unsigned long long iteration) {
	int id = threadIdx.x + (blockIdx.x * blockDim.x);

	atomicAdd(exec_count, 1);

	// Calculate prefix lengths
	int prefix_letter_counts[MAX_PATTERNS];
	int num_prefixes = sizeof(prefixes) / sizeof(prefixes[0]);
	for (int n = 0; n < num_prefixes && n < MAX_PATTERNS; ++n) {
		int letter_count = 0;
		for (; prefixes[n][letter_count] != 0; letter_count++);
		prefix_letter_counts[n] = letter_count;
	}

	// Calculate suffix lengths
	int suffix_letter_counts[MAX_PATTERNS];
	int num_suffixes = sizeof(suffixes) / sizeof(suffixes[0]);
	for (int n = 0; n < num_suffixes && n < MAX_PATTERNS; ++n) {
		int letter_count = 0;
		for (; suffixes[n][letter_count] != 0; letter_count++);
		suffix_letter_counts[n] = letter_count;
	}

	// Local Kernel State
	ge_p3 A;
	unsigned char seed[32]     = {0};
	unsigned char publick[32]  = {0};
	unsigned char privatek[64] = {0};
	char key[256]              = {0};

	// Copy secure seed for this thread (32 bytes per thread)
	for (int i = 0; i < 32; i++) {
		seed[i] = secure_seeds[id * 32 + i];
	}

	// Generate Random Key Data
	sha512_context md;

	for (int attempts = 0; attempts < ATTEMPTS_PER_EXECUTION; ++attempts) {
		// For subsequent attempts, derive new seed using SHA512
		// This is cryptographically secure: seed = SHA512(seed || attempt || iteration)[:32]
		if (attempts > 0) {
			unsigned char derive_input[48];  // 32 (seed) + 8 (attempt) + 8 (iteration)
			for (int i = 0; i < 32; i++) {
				derive_input[i] = seed[i];
			}
			// Add attempt counter
			derive_input[32] = (attempts >> 0) & 0xFF;
			derive_input[33] = (attempts >> 8) & 0xFF;
			derive_input[34] = (attempts >> 16) & 0xFF;
			derive_input[35] = (attempts >> 24) & 0xFF;
			derive_input[36] = 0;
			derive_input[37] = 0;
			derive_input[38] = 0;
			derive_input[39] = 0;
			// Add iteration counter
			derive_input[40] = (iteration >> 0) & 0xFF;
			derive_input[41] = (iteration >> 8) & 0xFF;
			derive_input[42] = (iteration >> 16) & 0xFF;
			derive_input[43] = (iteration >> 24) & 0xFF;
			derive_input[44] = (iteration >> 32) & 0xFF;
			derive_input[45] = (iteration >> 40) & 0xFF;
			derive_input[46] = (iteration >> 48) & 0xFF;
			derive_input[47] = (iteration >> 56) & 0xFF;

			// Hash to derive new seed
			sha512_context derive_md;
			sha512_init(&derive_md);
			sha512_update(&derive_md, derive_input, 48);
			unsigned char derive_hash[64];
			sha512_final(&derive_md, derive_hash);

			// Use first 32 bytes as new seed
			for (int i = 0; i < 32; i++) {
				seed[i] = derive_hash[i];
			}
		}

		// sha512_init Inlined
		md.curlen   = 0;
		md.length   = 0;
		md.state[0] = UINT64_C(0x6a09e667f3bcc908);
		md.state[1] = UINT64_C(0xbb67ae8584caa73b);
		md.state[2] = UINT64_C(0x3c6ef372fe94f82b);
		md.state[3] = UINT64_C(0xa54ff53a5f1d36f1);
		md.state[4] = UINT64_C(0x510e527fade682d1);
		md.state[5] = UINT64_C(0x9b05688c2b3e6c1f);
		md.state[6] = UINT64_C(0x1f83d9abfb41bd6b);
		md.state[7] = UINT64_C(0x5be0cd19137e2179);

		// sha512_update inlined for 32 byte input
		const unsigned char *in = seed;
		for (size_t i = 0; i < 32; i++) {
			md.buf[i + md.curlen] = in[i];
		}
		md.curlen += 32;

		// sha512_final inlined
		md.length += md.curlen * UINT64_C(8);
		md.buf[md.curlen++] = (unsigned char)0x80;

		while (md.curlen < 120) {
			md.buf[md.curlen++] = (unsigned char)0;
		}

		STORE64H(md.length, md.buf+120);

		// Inline sha512_compress
		uint64_t S[8], W[80], t0, t1;
		int i;

		for (i = 0; i < 8; i++) {
			S[i] = md.state[i];
		}

		for (i = 0; i < 16; i++) {
			LOAD64H(W[i], md.buf + (8*i));
		}

		for (i = 16; i < 80; i++) {
			W[i] = Gamma1(W[i - 2]) + W[i - 7] + Gamma0(W[i - 15]) + W[i - 16];
		}

		#define RND(a,b,c,d,e,f,g,h,i) \
		t0 = h + Sigma1(e) + Ch(e, f, g) + K[i] + W[i]; \
		t1 = Sigma0(a) + Maj(a, b, c);\
		d += t0; \
		h  = t0 + t1;

		for (i = 0; i < 80; i += 8) {
			RND(S[0],S[1],S[2],S[3],S[4],S[5],S[6],S[7],i+0);
			RND(S[7],S[0],S[1],S[2],S[3],S[4],S[5],S[6],i+1);
			RND(S[6],S[7],S[0],S[1],S[2],S[3],S[4],S[5],i+2);
			RND(S[5],S[6],S[7],S[0],S[1],S[2],S[3],S[4],i+3);
			RND(S[4],S[5],S[6],S[7],S[0],S[1],S[2],S[3],i+4);
			RND(S[3],S[4],S[5],S[6],S[7],S[0],S[1],S[2],i+5);
			RND(S[2],S[3],S[4],S[5],S[6],S[7],S[0],S[1],i+6);
			RND(S[1],S[2],S[3],S[4],S[5],S[6],S[7],S[0],i+7);
		}

		#undef RND

		for (i = 0; i < 8; i++) {
			md.state[i] = md.state[i] + S[i];
		}

		for (i = 0; i < 8; i++) {
			STORE64H(md.state[i], privatek+(8*i));
		}

		// ed25519 Hash Clamping
		privatek[0]  &= 248;
		privatek[31] &= 63;
		privatek[31] |= 64;

		// ed25519 curve multiplication to extract a public key.
		ge_scalarmult_base(&A, privatek);
		ge_p3_tobytes(publick, &A);

		size_t keysize = 256;
		b58enc(key, &keysize, publick, 32);

		// Get key length for suffix matching
		int key_len = 0;
		for (; key[key_len] != '\0' && key_len < 255; key_len++);

		bool matched = false;

		// Check all prefix patterns
		for (int pi = 0; pi < num_prefixes && !matched; ++pi) {
			if (prefix_letter_counts[pi] == 0) continue;

			for (int j = 0; j < prefix_letter_counts[pi]; ++j) {
				// Doesn't match this prefix
				if (!(prefixes[pi][j] == '?') && !(prefixes[pi][j] == key[j])) {
					break;
				}

				// Got to the end of the prefix pattern - it matched!
				if (j == (prefix_letter_counts[pi] - 1)) {
					matched = true;
					break;
				}
			}
		}

		// Check all suffix patterns
		for (int si = 0; si < num_suffixes && !matched; ++si) {
			if (suffix_letter_counts[si] == 0) continue;
			if (key_len < suffix_letter_counts[si]) continue;

			int start_pos = key_len - suffix_letter_counts[si];
			bool suffix_match = true;

			for (int j = 0; j < suffix_letter_counts[si]; ++j) {
				// Doesn't match this suffix
				if (!(suffixes[si][j] == '?') && !(suffixes[si][j] == key[start_pos + j])) {
					suffix_match = false;
					break;
				}
			}

			if (suffix_match) {
				matched = true;
			}
		}

		// If we found a match, record it
		if (matched) {
			atomicAdd(keys_found, 1);

			// Get a slot in the keypair buffer
			int slot = atomicAdd(keypair_count, 1);

			if (slot < MAX_KEYPAIRS_PER_ITERATION) {
				// Copy seed (32 bytes)
				for (int n = 0; n < 32; n++) {
					keypairs[slot].seed[n] = seed[n];
				}
				// Copy public key (32 bytes)
				for (int n = 0; n < 32; n++) {
					keypairs[slot].pubkey[n] = publick[n];
				}
				// Copy base58 address
				for (int n = 0; n < 64 && key[n] != '\0'; n++) {
					keypairs[slot].address[n] = key[n];
					if (n < 63) keypairs[slot].address[n+1] = '\0';
				}
				keypairs[slot].valid = 1;
			}

			// Print match for visibility
			printf("GPU %d MATCH %s [SECURE]\n", *gpu, key);
		}
	}
}

bool __device__ b58enc(
	char    *b58,
       	size_t  *b58sz,
       	uint8_t *data,
       	size_t  binsz
) {
	// Base58 Lookup Table
	const char b58digits_ordered[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

	const uint8_t *bin = data;
	int carry;
	size_t i, j, high, zcount = 0;
	size_t size;
	
	while (zcount < binsz && !bin[zcount])
		++zcount;
	
	size = (binsz - zcount) * 138 / 100 + 1;
	uint8_t buf[256];
	memset(buf, 0, size);
	
	for (i = zcount, high = size - 1; i < binsz; ++i, high = j)
	{
		for (carry = bin[i], j = size - 1; (j > high) || carry; --j)
		{
			carry += 256 * buf[j];
			buf[j] = carry % 58;
			carry /= 58;
			if (!j) {
				// Otherwise j wraps to maxint which is > high
				break;
			}
		}
	}
	
	for (j = 0; j < size && !buf[j]; ++j);
	
	if (*b58sz <= zcount + size - j) {
		*b58sz = zcount + size - j + 1;
		return false;
	}
	
	if (zcount) memset(b58, '1', zcount);
	for (i = zcount; j < size; ++i, ++j) b58[i] = b58digits_ordered[buf[j]];

	b58[i] = '\0';
	*b58sz = i + 1;
	
	return true;
}
