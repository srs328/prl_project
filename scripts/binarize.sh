#!/bin/sh

in=$1
out=$2

fslmaths $in -bin $out
