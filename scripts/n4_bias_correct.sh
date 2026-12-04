#!/bin/sh

in=$1
out=$2

N4BiasFieldCorrection -d 3 -i $in -o $out
