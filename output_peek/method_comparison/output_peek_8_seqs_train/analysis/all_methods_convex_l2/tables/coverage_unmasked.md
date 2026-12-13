## Số cặp có kết quả (unmasked)

| sequence | cặp (đề xuất + 2 baseline) | Naive | Adaptive-Naive | MUC | Convex-L2 [lambda_accel=0.25] | Convex-L2 [lambda_accel=4] | Convex-L2 [lambda_ori_accel=1] | Convex-L2 [lambda_ori_accel=16] | Convex-L2 w/o 2D-confidence weights | Convex-L2 w/o depth-outlier weights | Convex-L2 w/o FK bone lengths | Convex-L2 w/o temporal term | Convex-L2 w/o occlusion weights | Convex-L2 w/o root smoothing | Convex-L2 w/o SO(3) | Convex-L2 w/o reliability priors | Convex-L2 | đủ mọi phương pháp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 001_grappling2 | 722 | 722 | 722 | 722 | 722 | 722 | 722 | 722 | 722 | 722 | 722 | 722 | 722 | 722 | 722 | 722 | 722 | 722 |
| 004_grappling2 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 |
| 005_grappling2 | 420 | 420 | 420 | 420 | 420 | 420 | 420 | 420 | 420 | 420 | 420 | 420 | 420 | 420 | 420 | 420 | 420 | 420 |
| 008_grappling2 | 618 | 618 | 618 | 618 | 618 | 618 | 618 | 618 | 618 | 618 | 618 | 618 | 618 | 618 | 618 | 618 | 618 | 618 |
| 010_grappling2 | 720 | 720 | 720 | 720 | 720 | 720 | 720 | 720 | 720 | 720 | 720 | 720 | 720 | 720 | 720 | 720 | 720 | 720 |
| 012_grappling2 | 646 | 646 | 646 | 646 | 646 | 646 | 646 | 646 | 646 | 646 | 646 | 646 | 646 | 646 | 646 | 646 | 646 | 646 |
| 014_grappling2 | 590 | 590 | 590 | 590 | 590 | 590 | 590 | 590 | 590 | 590 | 590 | 590 | 590 | 590 | 590 | 590 | 590 | 590 |
| 016_grappling2 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 | 760 |

Cặp thiếu ở một phương pháp (vd MUC không có video của camera đó) chỉ bị bỏ khỏi so sánh có phương pháp đó.
