#ifndef CFOS_STRING_H
#define CFOS_STRING_H
#include <stddef.h>
void *memchr(const void *s, int c, size_t n);
int memcmp(const void *a, const void *b, size_t n);
void *memcpy(void *dest, const void *source, size_t n);
void *memmove(void *dest, const void *source, size_t n);
char *strrchr(const char *s, int c);
size_t strlen(const char *s);
size_t strnlen(const char *s, size_t n);
#endif
