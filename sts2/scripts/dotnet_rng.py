"""SUPERSEDED (2026-11-14): sts2 v0.109.0+ does not use System.Random; it uses MegaRandom (xoshiro256**) seeded from XxHash64, see act_bosses.py. The djb2 hash below also had the wrong
start value (the game uses 352654597 for both halves, not 5381), so the earlier negative results with it prove nothing about builds before v0.109.

System.Random as .NET implements it for a given seed (the Knuth subtractive generator, also what .NET 6+ uses when a seed is passed), and the string hashes the sts2 seed
conversion is guessed to use. Used by scripts/reverse_bosses.py."""
MBIG, MSEED = 2147483647, 161803398
M32 = 0xFFFFFFFF


def i32(x):
    x &= M32
    return x - (1 << 32) if x >= (1 << 31) else x


class DotNetRandom:
    def __init__(self, seed):
        seed = i32(seed)
        sa = [0] * 56
        sub = MBIG if seed == -(1 << 31) else abs(seed)
        mj = MSEED - sub
        sa[55] = mj
        mk, ii = 1, 0
        for _ in range(1, 55):
            ii += 21
            if ii >= 55:
                ii -= 55
            sa[ii] = mk
            mk = mj - mk
            if mk < 0:
                mk += MBIG
            mj = sa[ii]
        for _ in range(1, 5):
            for i in range(1, 56):
                j = 1 + (i + 30) % 55
                sa[i] -= sa[j]
                if sa[i] < 0:
                    sa[i] += MBIG
        self.sa, self.inext, self.inextp = sa, 0, 21

    def sample_int(self):
        self.inext += 1
        if self.inext >= 56:
            self.inext = 1
        self.inextp += 1
        if self.inextp >= 56:
            self.inextp = 1
        r = self.sa[self.inext] - self.sa[self.inextp]
        if r == MBIG:
            r -= 1
        if r < 0:
            r += MBIG
        self.sa[self.inext] = r
        return r

    def next_int(self, hi=None, lo=0):
        if hi is None:
            return self.sample_int()
        return int(self.sample_int() * (1.0 / MBIG) * (hi - lo)) + lo

    def next_double(self):
        return self.sample_int() * (1.0 / MBIG)


def det_hash(s):
    """the common 'GetDeterministicHashCode' string extension (djb2 variant, two interleaved hashes), as a signed 32 bit int"""
    h1 = h2 = 5381
    n = len(s)
    for i in range(0, n, 2):
        h1 = ((((h1 << 5) + h1) & M32) ^ ord(s[i])) & M32
        if i == n - 1:
            break
        h2 = ((((h2 << 5) + h2) & M32) ^ ord(s[i + 1])) & M32
    return i32(h1 + (h2 * 1566083941 & M32))


def dotnet_string_hash_unseeded_free(s):
    """djb2 on utf16 chars, a second plausible 'deterministic' hash"""
    h = 5381
    for ch in s:
        h = ((h << 5) + h + ord(ch)) & M32
    return i32(h)
