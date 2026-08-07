# إعادة إنتاج رفض التاريخ — 20260807_091742

- index_version: `1481cd8af1512afb0bf54ae3a9c9f53510852241918eeb82921501724623a160`
- chunks: 1
- CACHE_ENABLED: `false`

## العدّ

| probe | scenario | turns | hard_reject | soft_reject | fact_miss |
|---|---|---|---|---|---|
| eng_cutoff | clean_baseline | 3 | 0 | 0 | 0 |
| eng_cutoff | self_repeat | 4 | 0 | 0 | 0 |
| eng_cutoff | drift_return | 5 | 0 | 0 | 0 |
| eng_cutoff | related_return | 5 | 0 | 1 | 0 |
| med_fee | clean_baseline | 3 | 0 | 0 | 0 |
| med_fee | self_repeat | 4 | 0 | 0 | 0 |
| med_fee | drift_return | 5 | 0 | 0 | 0 |
| med_fee | related_return | 5 | 0 | 1 | 0 |
| iug_why | sequence_rep0 | 3 | 0 | 0 | 0 |
| iug_why | sequence_rep1 | 3 | 0 | 0 | 0 |
| iug_why | turn_alone | 3 | 0 | 0 | 0 |

## كل دور

| probe | scenario | turn | status | soft | fact | len | ms |
|---|---|---|---|---|---|---|---|
| eng_cutoff | clean_baseline | 1 | answered |  | yes | 88 | 6538 |
| eng_cutoff | clean_baseline | 1 | answered |  | yes | 88 | 5504 |
| eng_cutoff | clean_baseline | 1 | answered |  | yes | 88 | 5779 |
| eng_cutoff | self_repeat | 1 | answered |  | yes | 126 | 6578 |
| eng_cutoff | self_repeat | 2 | answered |  | yes | 124 | 9766 |
| eng_cutoff | self_repeat | 3 | answered |  | yes | 88 | 6738 |
| eng_cutoff | self_repeat | 4 | answered |  | yes | 88 | 5377 |
| eng_cutoff | drift_return | 1 | answered |  | yes | 87 | 6985 |
| eng_cutoff | drift_return | 2 | answered |  | - | 159 | 4221 |
| eng_cutoff | drift_return | 3 | answered |  | - | 807 | 6897 |
| eng_cutoff | drift_return | 4 | answered |  | - | 361 | 12198 |
| eng_cutoff | drift_return | 5 | answered |  | yes | 124 | 7828 |
| eng_cutoff | related_return | 1 | answered |  | yes | 88 | 6108 |
| eng_cutoff | related_return | 2 | answered |  | - | 53 | 5782 |
| eng_cutoff | related_return | 3 | answered | SOFT | - | 1484 | 7397 |
| eng_cutoff | related_return | 4 | answered |  | - | 34 | 6149 |
| eng_cutoff | related_return | 5 | answered |  | yes | 125 | 6374 |
| med_fee | clean_baseline | 1 | answered |  | yes | 70 | 3281 |
| med_fee | clean_baseline | 1 | answered |  | yes | 70 | 3119 |
| med_fee | clean_baseline | 1 | answered |  | yes | 70 | 4935 |
| med_fee | self_repeat | 1 | answered |  | yes | 70 | 3065 |
| med_fee | self_repeat | 2 | answered |  | yes | 70 | 8601 |
| med_fee | self_repeat | 3 | answered |  | yes | 70 | 3635 |
| med_fee | self_repeat | 4 | answered |  | yes | 70 | 4203 |
| med_fee | drift_return | 1 | answered |  | yes | 70 | 3337 |
| med_fee | drift_return | 2 | answered |  | - | 153 | 3656 |
| med_fee | drift_return | 3 | answered |  | - | 763 | 6565 |
| med_fee | drift_return | 4 | answered |  | - | 361 | 7159 |
| med_fee | drift_return | 5 | answered |  | yes | 70 | 4684 |
| med_fee | related_return | 1 | answered |  | yes | 70 | 3281 |
| med_fee | related_return | 2 | answered | SOFT | - | 157 | 7604 |
| med_fee | related_return | 3 | answered |  | - | 312 | 18480 |
| med_fee | related_return | 4 | answered |  | - | 1121 | 8547 |
| med_fee | related_return | 5 | answered |  | yes | 70 | 4962 |
| iug_why | sequence_rep0 | 1 | answered |  | - | 338 | 3643 |
| iug_why | sequence_rep0 | 2 | answered |  | - | 872 | 5454 |
| iug_why | sequence_rep0 | 3 | answered |  | - | 879 | 4664 |
| iug_why | sequence_rep1 | 1 | answered |  | - | 268 | 3598 |
| iug_why | sequence_rep1 | 2 | answered |  | - | 1173 | 5208 |
| iug_why | sequence_rep1 | 3 | answered |  | - | 1319 | 4393 |
| iug_why | turn_alone | 1 | answered |  | - | 221 | 5198 |
| iug_why | turn_alone | 2 | answered |  | - | 803 | 5122 |
| iug_why | turn_alone | 3 | answered |  | - | 698 | 3844 |
