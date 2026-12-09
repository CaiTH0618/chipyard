"""Independent reference composition of bound SharedSPM programs."""
import struct

from offline.backend.program import ENTRY, HEADER


def merge_shared(images):
    streams, descriptors = [], bytearray()
    for instance, image in enumerate(images):
        magic, version, count, directory, reserved = HEADER.unpack_from(image)
        if (magic, version, directory, reserved) != (b"CNPU", 2, 16, 0) or count not in (1, 2):
            raise ValueError("invalid SharedSPM image")
        entries = [ENTRY.unpack_from(image, directory + i * ENTRY.size) for i in range(count)]
        code_end = max(start + size for _, _, start, size, _ in entries)
        directory_base = len(streams)
        for kind, _, start, size, _ in entries:
            words = []
            for (word,) in struct.iter_unpack("<Q", image[start:start + size]):
                opcode, payload = word & 255, word >> 8
                if opcode == 0x10:
                    payload = (payload & ~0xffff) | ((payload & 0xffff) + directory_base)
                elif 0x20 <= opcode <= 0x24:
                    payload += len(descriptors) - code_end
                words.append((opcode, payload))
            streams.append((kind, instance, words))
        descriptors.extend(image[code_end:])

    start = HEADER.size + len(streams) * ENTRY.size
    descriptor_base = start + 8 * sum(len(words) for _, _, words in streams)
    result = bytearray(HEADER.pack(b"CNPU", 2, len(streams), HEADER.size, 0))
    for kind, instance, words in streams:
        result.extend(ENTRY.pack(kind, instance, start, len(words) * 8, 0))
        start += len(words) * 8
    for _, _, words in streams:
        for opcode, payload in words:
            if 0x20 <= opcode <= 0x24:
                payload += descriptor_base
            result.extend(struct.pack("<Q", opcode | payload << 8))
    return result + descriptors
