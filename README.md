This is a toy base64 decoder heavily based on the [excellent blog post by Sunny Young de la Sota](https://mcyoung.xyz/2023/11/27/simd-base64/).

It's made to benchmark 512-bit-wide dynamic swizzle implementations in the context of a real-world algorithm, so it's not as optimized as the one in the blog post. For simplicity, it ignores input validation and remainder handling.