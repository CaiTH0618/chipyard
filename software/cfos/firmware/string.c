#include <stdint.h>
#include "string.h"

void *memchr(const void *s, int c, size_t n)
{
    const unsigned char *p = s;
    for (; n; ++p, --n)
        if (*p == (unsigned char)c)
            return (void *)p;
    return NULL;
}

int memcmp(const void *a, const void *b, size_t n)
{
    const unsigned char *p = a, *q = b;
    for (; n; ++p, ++q, --n)
        if (*p != *q)
            return *p - *q;
    return 0;
}

void *memcpy(void *dest, const void *source, size_t n)
{
    unsigned char *p = dest;
    const unsigned char *q = source;
    while (n--)
        *p++ = *q++;
    return dest;
}

char *strrchr(const char *s, int c)
{
    const char *last = NULL;
    do {
        if (*s == (char)c)
            last = s;
    } while (*s++);
    return (char *)last;
}

size_t strlen(const char *s)
{
    const char *end = s;
    while (*end)
        ++end;
    return (size_t)(end - s);
}

size_t strnlen(const char *s, size_t n)
{
    const char *end = memchr(s, 0, n);
    return end ? (size_t)(end - s) : n;
}

void *memmove(void *dest, const void *source, size_t n)
{
    unsigned char *to = dest;
    const unsigned char *from = source;
    if ((uintptr_t)to <= (uintptr_t)from) {
        for (size_t i = 0; i < n; ++i)
            to[i] = from[i];
    } else {
        while (n) {
            --n;
            to[n] = from[n];
        }
    }
    return dest;
}
