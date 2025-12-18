# Solanity - GPU Vanity Address Generator for Solana

A CUDA-based tool for generating Solana vanity addresses (custom prefixes/suffixes) using GPU acceleration.

## Features

- **Secure Mode**: Uses `/dev/urandom` for cryptographically secure entropy
- **Prefix & Suffix Matching**: Find addresses starting OR ending with your pattern
- **Wildcard Support**: Use `?` to match any character (e.g., `p?mp` matches `pump`, `pAmp`, etc.)
- **Auto-save**: Keypairs saved to `keypairs/[address].json` in Solana CLI format
- **Multi-GPU Support**: Automatically detects and uses all available GPUs
- **H100 Optimized**: Configured for modern NVIDIA GPUs (sm_80+)

## Quick Start

### 1. Configure Patterns

Edit `src/config.h`:

```c
__device__ static char const *prefixes[] = {
    "pump",    // Find addresses starting with "pump"
};

__device__ static char const *suffixes[] = {
    "UwU",     // Find addresses ending with "UwU"
};
```

### 2. Build

```bash
export PATH=/usr/local/cuda/bin:$PATH
cd src
make clean && make
```

### 3. Run

```bash
LD_LIBRARY_PATH=./debug ./debug/cuda_ed25519_vanity
```

### 4. Results

Keypairs are saved to `src/keypairs/[address].json`:

```bash
ls keypairs/
# 7xK9abc...UwU.json
# pump123...xyz.json

# Verify with Solana CLI:
solana-keygen pubkey keypairs/7xK9abc...UwU.json
```

## Configuration Options

In `src/config.h`:

| Option | Description |
|--------|-------------|
| `MAX_ITERATIONS` | Max iterations before stopping |
| `STOP_AFTER_KEYS_FOUND` | Stop after finding N keys |
| `prefixes[]` | Patterns to match at start of address |
| `suffixes[]` | Patterns to match at end of address |

## Performance

Estimated matches per minute on H100 (80GB):

| Pattern Length | Probability | ~Matches/Min |
|----------------|-------------|--------------|
| 3 chars | 1 in 195K | 3,000 - 15,000 |
| 4 chars | 1 in 11M | 50 - 250 |
| 5 chars | 1 in 656M | 1 - 5 |
| 6 chars | 1 in 38B | ~1/hour |

## Security

This version uses **cryptographically secure** key generation:

- Entropy sourced from `/dev/urandom`
- SHA512-based seed derivation (no predictable increments)
- Seeds cleared from memory after use

Keys generated are safe for production use.

## Requirements

- NVIDIA GPU (Compute Capability 8.0+)
- CUDA Toolkit
- Linux

## Credits

- Original: [ChorusOne/solanity](https://github.com/ChorusOne/solanity)
- Fork with entropy: [limitedAtonement](https://github.com/limitedAtonement/solanity)
- This version: Added secure mode, suffix matching, and auto-save

## License

Apache 2.0
