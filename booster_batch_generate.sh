# simple example
python booster_generate_maps.py --data_path "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\train_balanced_640x192"  --load_weights_folder weights/MS/Monodepth2-Post/models/weights_19/ --post_process --eval_split eigen_benchmark --eval_stereo --output_dir "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\prediction" 

# log example
python booster_generate_maps.py --data_path "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\train_balanced_640x192"  --load_weights_folder weights/MS/Monodepth2-Log/models/weights_19/ --post_process --log --eval_split eigen_benchmark --eval_stereo --output_dir "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\prediction"

# To run evaluation
python booster_evaluate.py --data_path "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\train_balanced_640x192" --gt_root "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_gt\train\balanced" --pred_dir "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\prediction" --split_file "monodepth2\splits\eigen_benchmark\test_files.txt" --max_depth 80

# log uncert raw
python python booster_generate_maps_all.py --data_path "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\train_balanced_640x192" --load_weights_folder "weights/MS/Monodepth2-Post/models/weights_19/" --post_process --eval_split eigen_benchmark --output_dir "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\prediction" --eval_stereo --log

# log uncert qual
python booster_generate_maps_all.py --data_path "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\train_balanced_640x192" --load_weights_folder "weights/MS/Monodepth2-Log/models/weights_19/" --post_process --eval_split eigen_benchmark --output_dir "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\prediction" --eval_stereo --log --qual

# dropout uncert
python booster_generate_maps_all.py --data_path "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\train_balanced_640x192" --load_weights_folder "weights\MS\Monodepth2-Drop\models\weights_19" --post_process --eval_split eigen_benchmark --output_dir "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\prediction" --eval_stereo --dropout --qual

# bootstrap 5
python booster_generate_maps_all.py --data_path "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\train_balanced_640x192" --load_weights_folder "weights\MS\Monodepth2-Boot+Log\models" --post_process --eval_split eigen_benchmark --output_dir "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\prediction" --eval_stereo --log --bootstraps 5 --qual