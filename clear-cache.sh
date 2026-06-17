#!/bin/bash

echo "$(date) - START" >> /tmp/cache-clear.log
free -h >> /tmp/cache-clear.log
whoami >> /tmp/cache-clear.log
id >> /tmp/cache-clear.log

sync

echo 3 > /proc/sys/vm/drop_caches 2>> /tmp/cache-clear.err

echo "Exit code: $?" >> /tmp/cache-clear.log
echo "After running command" >> /tmp/cache-clear.log
free -h >> /tmp/cache-clear.log

echo "-------------------" >> /tmp/cache-clear.log
