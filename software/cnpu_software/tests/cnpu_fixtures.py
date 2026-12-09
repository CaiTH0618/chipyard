from io import BytesIO

from offline.backend.binder import ImageBinder, write_relocations
from offline.backend.target import Target


def quad():
    return Target("VCU128QuadCNPUSharedSPMConfig", 4, 512 * 1024, 32,
                  (4, 8, 4), (32, 64, 16, 16), 32, 32, 8, 128,
                  0x200000000, 0x200000000, 0x30000000, 4 << 20, 32, 64, 8, 2, 32)


def bind(image, relocations, values):
    table = BytesIO()
    groups = write_relocations(table, relocations)
    binder = ImageBinder(image, table.getvalue(), groups)
    binder.bind(values)
    return binder


def decode(machine, program):
    image, relocations = program.seal()
    instance = bind(image, relocations, dict(enumerate(machine.bases)))
    return machine.decode(instance.image, instance.hbm_sites)
