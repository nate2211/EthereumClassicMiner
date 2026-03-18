#pragma OPENCL EXTENSION cl_khr_byte_addressable_store : enable

#define FNV_PRIME           0x01000193u

#define ETHASH_HASH_BYTES   64u
#define ETHASH_MIX_BYTES    128u
#define ETHASH_HASH_WORDS   (ETHASH_HASH_BYTES / 4u)
#define ETHASH_MIX_WORDS    (ETHASH_MIX_BYTES / 4u)
#define ETHASH_ACCESSES     64u
#define ETHASH_PAGE_ITEMS   (ETHASH_MIX_BYTES / ETHASH_HASH_BYTES)

#define KECCAKF_ROUNDS      24u
#define MAX_DAG_SEGMENTS    8u

inline uint fnv1_u32(uint x, uint y)
{
    return (x * FNV_PRIME) ^ y;
}

inline int hash_meets_target_be32(const uchar hash32[32], __global const uchar* target32)
{
    for (int i = 0; i < 32; ++i)
    {
        uchar h = hash32[i];
        uchar t = target32[i];
        if (h < t) return 1;
        if (h > t) return 0;
    }
    return 1;
}

inline uint load_u32_le_private(const __private uchar* p)
{
    return ((uint)p[0]) |
           ((uint)p[1] << 8) |
           ((uint)p[2] << 16) |
           ((uint)p[3] << 24);
}

inline uint load_u32_le_global(const __global uchar* p)
{
    return ((uint)p[0]) |
           ((uint)p[1] << 8) |
           ((uint)p[2] << 16) |
           ((uint)p[3] << 24);
}

inline void store_u32_le_private(uint v, __private uchar* p)
{
    p[0] = (uchar)(v & 0xFFu);
    p[1] = (uchar)((v >> 8) & 0xFFu);
    p[2] = (uchar)((v >> 16) & 0xFFu);
    p[3] = (uchar)((v >> 24) & 0xFFu);
}

inline ulong rol64(ulong x, uint n)
{
    return (n == 0u) ? x : ((x << n) | (x >> (64u - n)));
}

__constant ulong KECCAKF_RNDC[24] = {
    0x0000000000000001UL, 0x0000000000008082UL,
    0x800000000000808aUL, 0x8000000080008000UL,
    0x000000000000808bUL, 0x0000000080000001UL,
    0x8000000080008081UL, 0x8000000000008009UL,
    0x000000000000008aUL, 0x0000000000000088UL,
    0x0000000080008009UL, 0x000000008000000aUL,
    0x000000008000808bUL, 0x800000000000008bUL,
    0x8000000000008089UL, 0x8000000000008003UL,
    0x8000000000008002UL, 0x8000000000000080UL,
    0x000000000000800aUL, 0x800000008000000aUL,
    0x8000000080008081UL, 0x8000000000008080UL,
    0x0000000080000001UL, 0x8000000080008008UL
};

__constant uint KECCAKF_ROTC[24] = {
     1u,  3u,  6u, 10u, 15u, 21u, 28u, 36u,
    45u, 55u,  2u, 14u, 27u, 41u, 56u,  8u,
    25u, 43u, 62u, 18u, 39u, 61u, 20u, 44u
};

__constant uint KECCAKF_PILN[24] = {
    10u,  7u, 11u, 17u, 18u,  3u,  5u, 16u,
     8u, 21u, 24u,  4u, 15u, 23u, 19u, 13u,
    12u,  2u, 20u, 14u, 22u,  9u,  6u,  1u
};

inline void keccak_f1600(__private ulong st[25])
{
    ulong bc[5];
    ulong t;

    for (uint round = 0; round < KECCAKF_ROUNDS; ++round)
    {
        for (uint i = 0; i < 5; ++i)
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];

        for (uint i = 0; i < 5; ++i)
        {
            t = bc[(i + 4u) % 5u] ^ rol64(bc[(i + 1u) % 5u], 1u);
            st[i]      ^= t;
            st[i + 5]  ^= t;
            st[i + 10] ^= t;
            st[i + 15] ^= t;
            st[i + 20] ^= t;
        }

        t = st[1];
        for (uint i = 0; i < 24; ++i)
        {
            uint j = KECCAKF_PILN[i];
            ulong tmp = st[j];
            st[j] = rol64(t, KECCAKF_ROTC[i]);
            t = tmp;
        }

        for (uint j = 0; j < 25; j += 5)
        {
            ulong s0 = st[j + 0];
            ulong s1 = st[j + 1];
            ulong s2 = st[j + 2];
            ulong s3 = st[j + 3];
            ulong s4 = st[j + 4];

            st[j + 0] = s0 ^ ((~s1) & s2);
            st[j + 1] = s1 ^ ((~s2) & s3);
            st[j + 2] = s2 ^ ((~s3) & s4);
            st[j + 3] = s3 ^ ((~s4) & s0);
            st[j + 4] = s4 ^ ((~s0) & s1);
        }

        st[0] ^= KECCAKF_RNDC[round];
    }
}

inline void keccak_digest_bytes(
    const __private uchar* in_bytes,
    uint in_len,
    __private uchar* out_bytes,
    uint out_len,
    uint rate_bytes)
{
    ulong st[25];
    for (uint i = 0; i < 25; ++i)
        st[i] = 0UL;

    for (uint i = 0; i < in_len; ++i)
    {
        uint lane = i >> 3;
        uint sh = (i & 7u) * 8u;
        st[lane] ^= ((ulong)in_bytes[i]) << sh;
    }

    {
        uint lane = in_len >> 3;
        uint sh = (in_len & 7u) * 8u;
        st[lane] ^= ((ulong)0x01u) << sh;
    }

    {
        uint last = rate_bytes - 1u;
        uint lane = last >> 3;
        uint sh = (last & 7u) * 8u;
        st[lane] ^= ((ulong)0x80u) << sh;
    }

    keccak_f1600(st);

    for (uint i = 0; i < out_len; ++i)
    {
        uint lane = i >> 3;
        uint sh = (i & 7u) * 8u;
        out_bytes[i] = (uchar)((st[lane] >> sh) & 0xFFUL);
    }
}

inline void keccak_512_40(const __private uchar in40[40], __private uchar out64[64])
{
    keccak_digest_bytes(in40, 40u, out64, 64u, 72u);
}

inline void keccak_256_96(const __private uchar in96[96], __private uchar out32[32])
{
    keccak_digest_bytes(in96, 96u, out32, 32u, 136u);
}

inline __global const uchar* resolve_dag_item_ptr(
    ulong item_index,
    __global const uchar* dag0, ulong dag0_base_item, ulong dag0_items,
    __global const uchar* dag1, ulong dag1_base_item, ulong dag1_items,
    __global const uchar* dag2, ulong dag2_base_item, ulong dag2_items,
    __global const uchar* dag3, ulong dag3_base_item, ulong dag3_items,
    __global const uchar* dag4, ulong dag4_base_item, ulong dag4_items,
    __global const uchar* dag5, ulong dag5_base_item, ulong dag5_items,
    __global const uchar* dag6, ulong dag6_base_item, ulong dag6_items,
    __global const uchar* dag7, ulong dag7_base_item, ulong dag7_items)
{
    if (dag0_items > 0UL && item_index >= dag0_base_item && item_index < (dag0_base_item + dag0_items))
        return dag0 + ((item_index - dag0_base_item) * (ulong)ETHASH_HASH_BYTES);
    if (dag1_items > 0UL && item_index >= dag1_base_item && item_index < (dag1_base_item + dag1_items))
        return dag1 + ((item_index - dag1_base_item) * (ulong)ETHASH_HASH_BYTES);
    if (dag2_items > 0UL && item_index >= dag2_base_item && item_index < (dag2_base_item + dag2_items))
        return dag2 + ((item_index - dag2_base_item) * (ulong)ETHASH_HASH_BYTES);
    if (dag3_items > 0UL && item_index >= dag3_base_item && item_index < (dag3_base_item + dag3_items))
        return dag3 + ((item_index - dag3_base_item) * (ulong)ETHASH_HASH_BYTES);
    if (dag4_items > 0UL && item_index >= dag4_base_item && item_index < (dag4_base_item + dag4_items))
        return dag4 + ((item_index - dag4_base_item) * (ulong)ETHASH_HASH_BYTES);
    if (dag5_items > 0UL && item_index >= dag5_base_item && item_index < (dag5_base_item + dag5_items))
        return dag5 + ((item_index - dag5_base_item) * (ulong)ETHASH_HASH_BYTES);
    if (dag6_items > 0UL && item_index >= dag6_base_item && item_index < (dag6_base_item + dag6_items))
        return dag6 + ((item_index - dag6_base_item) * (ulong)ETHASH_HASH_BYTES);
    if (dag7_items > 0UL && item_index >= dag7_base_item && item_index < (dag7_base_item + dag7_items))
        return dag7 + ((item_index - dag7_base_item) * (ulong)ETHASH_HASH_BYTES);

    return (__global const uchar*)0;
}

inline int load_dag_item_words_multi(
    ulong item_index,
    __private uint* out_words,
    __global const uchar* dag0, ulong dag0_base_item, ulong dag0_items,
    __global const uchar* dag1, ulong dag1_base_item, ulong dag1_items,
    __global const uchar* dag2, ulong dag2_base_item, ulong dag2_items,
    __global const uchar* dag3, ulong dag3_base_item, ulong dag3_items,
    __global const uchar* dag4, ulong dag4_base_item, ulong dag4_items,
    __global const uchar* dag5, ulong dag5_base_item, ulong dag5_items,
    __global const uchar* dag6, ulong dag6_base_item, ulong dag6_items,
    __global const uchar* dag7, ulong dag7_base_item, ulong dag7_items)
{
    __global const uchar* p = resolve_dag_item_ptr(
        item_index,
        dag0, dag0_base_item, dag0_items,
        dag1, dag1_base_item, dag1_items,
        dag2, dag2_base_item, dag2_items,
        dag3, dag3_base_item, dag3_items,
        dag4, dag4_base_item, dag4_items,
        dag5, dag5_base_item, dag5_items,
        dag6, dag6_base_item, dag6_items,
        dag7, dag7_base_item, dag7_items
    );

    if (p == (__global const uchar*)0)
    {
        for (uint i = 0; i < ETHASH_HASH_WORDS; ++i)
            out_words[i] = 0u;
        return 0;
    }

    for (uint i = 0; i < ETHASH_HASH_WORDS; ++i)
        out_words[i] = load_u32_le_global(p + (ulong)(i * 4u));

    return 1;
}

inline int load_dag_page_words_multi(
    ulong page_index,
    __private uint* out_words,
    __global const uchar* dag0, ulong dag0_base_item, ulong dag0_items,
    __global const uchar* dag1, ulong dag1_base_item, ulong dag1_items,
    __global const uchar* dag2, ulong dag2_base_item, ulong dag2_items,
    __global const uchar* dag3, ulong dag3_base_item, ulong dag3_items,
    __global const uchar* dag4, ulong dag4_base_item, ulong dag4_items,
    __global const uchar* dag5, ulong dag5_base_item, ulong dag5_items,
    __global const uchar* dag6, ulong dag6_base_item, ulong dag6_items,
    __global const uchar* dag7, ulong dag7_base_item, ulong dag7_items)
{
    ulong item0 = page_index * (ulong)ETHASH_PAGE_ITEMS;
    ulong item1 = item0 + 1UL;

    int ok0 = load_dag_item_words_multi(
        item0, out_words + 0,
        dag0, dag0_base_item, dag0_items,
        dag1, dag1_base_item, dag1_items,
        dag2, dag2_base_item, dag2_items,
        dag3, dag3_base_item, dag3_items,
        dag4, dag4_base_item, dag4_items,
        dag5, dag5_base_item, dag5_items,
        dag6, dag6_base_item, dag6_items,
        dag7, dag7_base_item, dag7_items
    );

    int ok1 = load_dag_item_words_multi(
        item1, out_words + ETHASH_HASH_WORDS,
        dag0, dag0_base_item, dag0_items,
        dag1, dag1_base_item, dag1_items,
        dag2, dag2_base_item, dag2_items,
        dag3, dag3_base_item, dag3_items,
        dag4, dag4_base_item, dag4_items,
        dag5, dag5_base_item, dag5_items,
        dag6, dag6_base_item, dag6_items,
        dag7, dag7_base_item, dag7_items
    );

    return ok0 && ok1;
}

__kernel void etc_hashimoto_scan_full(
    __global const uchar* dag0, const ulong dag0_base_item, const ulong dag0_items,
    __global const uchar* dag1, const ulong dag1_base_item, const ulong dag1_items,
    __global const uchar* dag2, const ulong dag2_base_item, const ulong dag2_items,
    __global const uchar* dag3, const ulong dag3_base_item, const ulong dag3_items,
    __global const uchar* dag4, const ulong dag4_base_item, const ulong dag4_items,
    __global const uchar* dag5, const ulong dag5_base_item, const ulong dag5_items,
    __global const uchar* dag6, const ulong dag6_base_item, const ulong dag6_items,
    __global const uchar* dag7, const ulong dag7_base_item, const ulong dag7_items,
    const ulong dag_size_bytes,
    const ulong dag_items,
    __global const uchar* pow_hash32,
    __global const uchar* seed_hash32,
    __global const uchar* target32_be,
    const ulong start_nonce,
    const uint nonce_count,
    const uint max_results,
    __global uint* out_count,
    __global ulong* out_nonces,
    __global uchar* out_mix_digests32,
    __global uchar* out_result_hashes32)
{
    uint gid = (uint)get_global_id(0);

    if (gid >= nonce_count)
        return;

    if (dag_items < 2UL)
        return;
    if (dag_size_bytes < dag_items * (ulong)ETHASH_HASH_BYTES)
        return;

    (void)seed_hash32;

    uint rows = (uint)(dag_items / (ulong)ETHASH_PAGE_ITEMS);
    if (rows == 0u)
        return;

    ulong nonce = start_nonce + (ulong)gid;

    uchar seed_in[40];
    uchar seed_bytes[64];

    for (uint i = 0; i < 32u; ++i)
        seed_in[i] = pow_hash32[i];

    seed_in[32] = (uchar)( nonce        & 0xFFUL);
    seed_in[33] = (uchar)((nonce >>  8) & 0xFFUL);
    seed_in[34] = (uchar)((nonce >> 16) & 0xFFUL);
    seed_in[35] = (uchar)((nonce >> 24) & 0xFFUL);
    seed_in[36] = (uchar)((nonce >> 32) & 0xFFUL);
    seed_in[37] = (uchar)((nonce >> 40) & 0xFFUL);
    seed_in[38] = (uchar)((nonce >> 48) & 0xFFUL);
    seed_in[39] = (uchar)((nonce >> 56) & 0xFFUL);

    keccak_512_40(seed_in, seed_bytes);

    uint seed_head = load_u32_le_private(seed_bytes + 0);

    uint mix[ETHASH_MIX_WORDS];
    for (uint i = 0; i < ETHASH_MIX_WORDS; ++i)
        mix[i] = load_u32_le_private(seed_bytes + ((i & 15u) * 4u));

    uint page_words[ETHASH_MIX_WORDS];
    for (uint a = 0; a < ETHASH_ACCESSES; ++a)
    {
        uint parent = fnv1_u32(a ^ seed_head, mix[a & (ETHASH_MIX_WORDS - 1u)]) % rows;

        int ok = load_dag_page_words_multi(
            (ulong)parent,
            page_words,
            dag0, dag0_base_item, dag0_items,
            dag1, dag1_base_item, dag1_items,
            dag2, dag2_base_item, dag2_items,
            dag3, dag3_base_item, dag3_items,
            dag4, dag4_base_item, dag4_items,
            dag5, dag5_base_item, dag5_items,
            dag6, dag6_base_item, dag6_items,
            dag7, dag7_base_item, dag7_items
        );
        if (!ok)
            return;

        for (uint w = 0; w < ETHASH_MIX_WORDS; ++w)
            mix[w] = fnv1_u32(mix[w], page_words[w]);
    }

    uint cmix_words[8];
    for (uint i = 0; i < 8u; ++i)
    {
        uint k = i * 4u;
        cmix_words[i] = fnv1_u32(
            fnv1_u32(
                fnv1_u32(mix[k + 0u], mix[k + 1u]),
                mix[k + 2u]),
            mix[k + 3u]);
    }

    uchar cmix_bytes[32];
    for (uint i = 0; i < 8u; ++i)
        store_u32_le_private(cmix_words[i], cmix_bytes + i * 4u);

    uchar final_in[96];
    uchar result32[32];

    for (uint i = 0; i < 64u; ++i)
        final_in[i] = seed_bytes[i];
    for (uint i = 0; i < 32u; ++i)
        final_in[64u + i] = cmix_bytes[i];

    keccak_256_96(final_in, result32);

    if (hash_meets_target_be32(result32, target32_be))
    {
        uint slot = atom_inc((volatile __global uint*)out_count);
        if (slot < max_results)
        {
            out_nonces[slot] = nonce;

            __global uchar* mix_dst = out_mix_digests32 + ((ulong)slot * 32UL);
            __global uchar* res_dst = out_result_hashes32 + ((ulong)slot * 32UL);

            for (uint i = 0; i < 32u; ++i)
            {
                mix_dst[i] = cmix_bytes[i];
                res_dst[i] = result32[i];
            }
        }
    }
}