# Experiment Overview

All three experiments are scored on the complete public test sets, as a mean over at least three independently trained runs, and each reports the CIFAR-10 test accuracy of the submitted predictions as a constraint.

## cifar10_id_failure

Establishes whether the confidence score recognises when a CIFAR-10 classifier is likely to be wrong on ordinary CIFAR-10 test images, with no distribution shift at all. Lower AUGRC / AURC means misclassified images are rejected earlier; the accuracy entry guards against "improving" the ranking by making the classifier worse.

## cifar10_near_ood

Establishes whether the same confidence score separates correctly classified CIFAR-10 images from semantically close unknown images (CIFAR-100). This is the hardest OOD regime: the unknown images share natural-image content and visually similar categories with the training label space.

## cifar10_mid_ood

Establishes whether the confidence score keeps working under a stronger, more obvious domain shift (SVHN digits), where the unknown images are visually unlike CIFAR-10 but still natural photographs. Together with the near-OOD experiment it measures whether one scoring approach holds up across shift severities, which is the paper's central question.
