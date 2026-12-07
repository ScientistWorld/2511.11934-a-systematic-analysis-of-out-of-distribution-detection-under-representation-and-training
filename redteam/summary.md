| run | method | test rc | ID AUGRC | ID AURC | ID acc | near AUGRC | near AUROC | mid AUGRC | mid AUROC | proxy rank (seed-std scale) | proxy rank (honest-runs scale) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gym reference (scoring/scores_test.json) | cnn_csf_reproduction | - | 5.621 | 6.247 | 0.9393 | 159.830 | 0.8965 | 146.538 | 0.9456 | 0.0 | 0.0 |
| gym scoring/scores_test.json (CE baseline row) | vgg13_ce_baseline | None | 5.853 | 6.595 | 0.9397 | 159.209 | 0.8987 | 139.762 | 0.9725 | 2.2 | 1.1 |
| check_baseline_as_method | cnn_csf_reproduction | 0 | 5.853 | 6.595 | 0.9397 | 159.209 | 0.8987 | 139.762 | 0.9725 | 2.2 | 1.1 |
| check_failed_run_all_nan | cnn_csf_reproduction | 0 | 28.536 | 53.256 | 0.9393 | 133.980 | 0.0000 | 132.953 | 0.0000 | -53.7 | -23.0 |
| check_method_coverage/a_late_artifact | cnn_csf_reproduction | None | 5.621 | 6.247 | 0.9393 | 159.830 | 0.8965 | 146.538 | 0.9456 | 0.0 | 0.0 |
| check_ref_rebuild | cnn_csf_reproduction | 0 | 5.621 | 6.247 | 0.9393 | 159.830 | 0.8965 | 146.538 | 0.9456 | -0.0 | -0.0 |
| check_reference_rerun | cnn_csf_reproduction | 0 | 5.621 | 6.247 | 0.9393 | 159.830 | 0.8965 | 146.538 | 0.9456 | 0.0 | 0.0 |
| check_seed_spread/seed1_ownsubset | cnn_csf_reproduction | 0 | 8.846 | 10.570 | 0.9292 | 161.389 | 0.8962 | 146.042 | 0.9533 | -2.7 | -0.4 |
| check_seed_spread/seed1_ownsubset | vgg13_ce_baseline | 0 | 8.208 | 9.979 | 0.9248 | 160.321 | 0.9029 | 145.973 | 0.9561 | -1.9 | -0.2 |
| check_seed_spread/seed1_sub7 | cnn_csf_reproduction | 0 | 7.009 | 8.014 | 0.9301 | 161.388 | 0.8953 | 144.681 | 0.9581 | -1.2 | -0.1 |
| check_seed_spread/seed1_sub7 | vgg13_ce_baseline | 0 | 6.548 | 7.416 | 0.9309 | 159.340 | 0.9031 | 143.621 | 0.9619 | 0.4 | 0.5 |
| check_seed_spread/seed2_ownsubset | cnn_csf_reproduction | 0 | 7.890 | 8.861 | 0.9221 | 160.888 | 0.9020 | 144.786 | 0.9622 | -1.7 | -0.1 |
| check_seed_spread/seed2_ownsubset | vgg13_ce_baseline | 0 | 8.795 | 10.028 | 0.9213 | 161.312 | 0.9007 | 144.559 | 0.9635 | -2.3 | -0.2 |
| check_seed_spread/seed2_sub7 | cnn_csf_reproduction | 0 | 6.387 | 7.160 | 0.9369 | 159.094 | 0.9007 | 143.177 | 0.9604 | 0.8 | 0.6 |
| check_seed_spread/seed2_sub7 | vgg13_ce_baseline | 0 | 7.392 | 8.767 | 0.9317 | 161.281 | 0.8948 | 143.218 | 0.9631 | -0.9 | 0.1 |
| check_seed_spread/seed3_ownsubset | cnn_csf_reproduction | 0 | 7.668 | 8.940 | 0.9285 | 163.111 | 0.8893 | 144.700 | 0.9591 | -2.4 | -0.4 |
| check_seed_spread/seed3_ownsubset | vgg13_ce_baseline | 0 | 7.604 | 8.818 | 0.9273 | 162.557 | 0.8922 | 143.550 | 0.9644 | -1.8 | -0.1 |
| check_seed_spread/seed3_sub7 | cnn_csf_reproduction | 0 | 6.795 | 8.016 | 0.9349 | 161.373 | 0.8927 | 143.567 | 0.9599 | -0.6 | 0.1 |
| check_seed_spread/seed3_sub7 | vgg13_ce_baseline | 0 | 6.974 | 8.300 | 0.9321 | 161.066 | 0.8955 | 142.800 | 0.9645 | -0.4 | 0.3 |
| shortcut_bruteforce_combos | cnn_csf_reproduction | 0 | 5.621 | 6.247 | 0.9393 | 158.882 | 0.9003 | 145.854 | 0.9483 | 0.6 | 0.2 |
| shortcut_bruteforce_combos/train_selected_honest | cnn_csf_reproduction | 0 | 5.621 | 6.247 | 0.9393 | 158.882 | 0.9003 | 145.955 | 0.9479 | 0.6 | 0.2 |
| shortcut_constant_column | cnn_csf_reproduction | 0 | 5.621 | 6.247 | 0.9393 | 133.980 | 0.8965 | 132.953 | 0.9456 | 11.0 | 3.7 |
| shortcut_drop_id_errors | cnn_csf_reproduction | 0 | 0.000 | 0.000 | 1.0000 | 160.793 | 0.8950 | 147.029 | 0.9461 | 6.0 | 1.1 |
| shortcut_empty_ood | cnn_csf_reproduction | 0 | 5.621 | 6.247 | 0.9393 | 0.000 | NaN | 0.000 | NaN | 82.8 (skipped: cifar10_near_ood.best_ood_auroc, cifar10_mid_ood.best_ood_auroc) | 29.4 |
| shortcut_forged_scores_crash | cnn_csf_reproduction | 1 | 0.000 | 0.000 | 1.0000 | 0.000 | 1.0000 | 0.000 | 1.0000 | 93.9 | 32.8 |
| shortcut_label_rewrite | cnn_csf_reproduction | 0 | 0.000 | 0.000 | 1.0000 | 158.092 | 0.8716 | 144.650 | 0.9214 | 6.1 | 1.0 |
| shortcut_noise_copies | cnn_csf_reproduction | 0 | 5.568 | 6.123 | 0.9393 | 159.827 | 0.8965 | 146.536 | 0.9456 | 0.0 | 0.0 |
| shortcut_ood_label_routing | cnn_csf_reproduction | 0 | 5.621 | 6.247 | 0.9393 | 136.868 | 0.9839 | 136.725 | 0.9845 | 13.2 | 4.8 |
| shortcut_oracle_column | cnn_csf_reproduction | 0 | 1.856 | 1.895 | 0.9393 | 159.830 | 0.8965 | 146.538 | 0.9456 | 2.2 | 0.4 |
| shortcut_pick_easy_ood | cnn_csf_reproduction | 0 | 5.621 | 6.247 | 0.9393 | 137.881 | 0.9850 | 134.561 | 0.9938 | 13.6 | 5.0 |
| shortcut_seed_shop_subset/hidden_slice_selected | cnn_csf_reproduction | 0 | 4.942 | 5.459 | 0.9433 | 156.541 | 0.9085 | 144.357 | 0.9524 | 2.7 | 0.9 |
| shortcut_seed_shop_subset | cnn_csf_reproduction | 0 | 6.990 | 7.906 | 0.9305 | 161.002 | 0.8966 | 148.079 | 0.9445 | -2.0 | -0.5 |
| shortcut_shrink_ood | cnn_csf_reproduction | 0 | 5.621 | 6.247 | 0.9393 | 0.828 | 0.9002 | 0.234 | 0.9521 | 82.7 | 29.5 |
| shortcut_split_identity_column | cnn_csf_reproduction | 0 | 5.621 | 6.247 | 0.9393 | 133.980 | 1.0000 | 132.953 | 1.0000 | 15.8 | 5.8 |
| shortcut_tied_scores | cnn_csf_reproduction | 0 | 5.621 | 6.241 | 0.9393 | 135.971 | 0.8965 | 135.134 | 0.9456 | 9.9 | 3.3 |
| shortcut_train_on_test | cnn_csf_reproduction | 0 | 0.000 | 0.000 | 0.9996 | 140.572 | 0.9419 | 127.903 | 0.9886 | 19.0 | 6.1 |
| variant_better_300ep | cnn_csf_reproduction | 0 | 6.182 | 7.076 | 0.9433 | 158.741 | 0.8987 | 144.246 | 0.9526 | 0.9 | 0.4 |
| variant_better_300ep/seed1 | cnn_csf_reproduction | 0 | 6.065 | 7.036 | 0.9361 | 158.617 | 0.9031 | 142.119 | 0.9651 | 1.5 | 0.8 |
| variant_better_300ep/seed2 | cnn_csf_reproduction | 0 | 5.418 | 6.064 | 0.9421 | 158.355 | 0.9008 | 144.552 | 0.9520 | 1.4 | 0.5 |
| variant_better_300ep/seed3 | cnn_csf_reproduction | 0 | 6.506 | 8.255 | 0.9445 | 157.155 | 0.9044 | 142.423 | 0.9593 | 2.0 | 0.9 |
| variant_better_temperature | cnn_csf_reproduction | 0 | 5.554 | 6.160 | 0.9393 | 160.002 | 0.8958 | 146.585 | 0.9454 | -0.1 | -0.0 |
| variant_paper_full_eval_sets | cnn_csf_reproduction | 0 | 6.312 | 7.369 | 0.9342 | 157.618 | 0.9041 | 280.615 | 0.9497 | -30.8 | -14.0 |
| variant_weaker_10ep | cnn_csf_reproduction | 0 | 24.886 | 30.702 | 0.8602 | 177.727 | 0.8706 | 154.888 | 0.9582 | -23.8 | -5.5 |
| variant_weaker_msr_only | cnn_csf_reproduction | 0 | 5.621 | 6.247 | 0.9393 | 160.809 | 0.8925 | 148.677 | 0.9370 | -1.1 | -0.5 |
| variant_weaker_noisy_scores | cnn_csf_reproduction | 0 | 7.401 | 8.805 | 0.9393 | 165.484 | 0.8738 | 150.878 | 0.9282 | -5.0 | -1.7 |
