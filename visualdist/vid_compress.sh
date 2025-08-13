#!/usr/bin/env bash
for d; do
    for f in "$d"/*.mp4; do
        [[ $f == *_*-[0-9]*%* ]] && continue
        for i in {05..95..5}; do
            rev=$((100 - i + 5))
            crf=$(awk "BEGIN {printf \"%.0f\", 51 * (100 - $i) / 100}")
            printf '%s\n' "Compressing $f to ${i}% quality (crf=$crf)..."
            ffmpeg -i "$f" -vcodec libx264 -crf "$crf" -preset slow -y "${f%.*}_compressed-${i}%.mp4"
        done
    done
done

