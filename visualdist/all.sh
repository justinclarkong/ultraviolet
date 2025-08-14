#!/usr/bin/env bash
cd "${0%%/*}" || exit
for i in ../input/images/*; do
	./crop.sh "$i"
	./filter.sh "$i"
	./scale.sh "$i"
	./compress.sh "$i"
done
