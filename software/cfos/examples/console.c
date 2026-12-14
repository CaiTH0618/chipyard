#include "cfos.h"

int cfos_entry(const struct cfos_args *args)
{
    if (args->rank || args->active_harts != 1)
        return 1;
    char buffer[256];
    long count;
    while ((count = cfos_read(buffer, sizeof(buffer))) > 0) {
        long done = 0;
        while (done < count) {
            long written = cfos_write(buffer + done, count - done);
            if (written <= 0)
                return 2;
            done += written;
        }
    }
    cfos_exit(count < 0 ? 3 : 0);
}
