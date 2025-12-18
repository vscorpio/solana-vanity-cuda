#ifndef VANITY_CONFIG
#define VANITY_CONFIG

static int const MAX_ITERATIONS = 1000000;
static int const STOP_AFTER_KEYS_FOUND = 100000;
__device__ const int ATTEMPTS_PER_EXECUTION = 100000;
__device__ const int MAX_PATTERNS = 10;

__device__ static char const *prefixes[] = {
	"",
};

__device__ static char const *suffixes[] = {
	"UwU",
};

#endif
