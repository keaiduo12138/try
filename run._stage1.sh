screen -S yyf
screen -r yyf

conda run -n EVIF python /data1/home/yyf/EVIF--/task_stage1_dual_restoration_v1/train.py \
  -c /data1/home/yyf/EVIF--/task_stage1_dual_restoration_v1/config/stage1_dual_v1.json -d 0

  python train_dual_stream.py -c config/dual_stream.json --bs 4 --len_epoch 1000

Saving checkpoint: experiments/stage1_dual_restoration_v1/models/stage1_dual_restoration_v1/0117_190706/checkpoint-epoch200.pth ...
Saving current best: model_best.pth ...
 
python /data1/home/yyf/EVIF--/task_stage1_dual_restoration_v1/inference.py \
  --checkpoint_path /data1/home/yyf/EVIF--/task_dual_stream/experiments/stage1_dual_restoration_v1/models/stage1_dual_restoration_v1/0117_190706/model_best.pth \
  --events_file_path /data1/yzj/KAIST_EVIF_data/evt_rec_h5_dataset/set00/Visible_V000/data.h5 \
  --deblur_file_path /data1/yzj/KAIST_EVIF_data/infrare_deblur_h5_dataset_with_vis_gt_blur_newnew_thin_copy/set00/LWIR_V000/data.h5 \
  --output_folder /data1/home/yyf/EVIF--/task_stage1_dual_restoration_v1/output_visir_2 \
  --device 0

  conda run -n EVIF python "/data1/home/yyf/EVIF--/task_stage1_dual_restoration_v1 copy/inference.py" \
  --dataset gopro \
  --checkpoint_path "/data1/home/yyf/EVIF--/task_dual_stream/experiments/stage1_dual_restoration_v1/models/stage1_dual_restoration_v1/0117_190706/model_best.pth" \
  --gopro_h5_path "/data3/yzj/GOPRO_rawevents/test/GOPR0868_11_00.h5" \
  --output_folder "/data1/home/yyf/EVIF--/task_stage1_dual_restoration_v1 copy/output_gopro_debug/GOPR0868_11_00" \
  --device 0


  v1.1 ablation
  conda run -n EVIF python train.py \
  -c config/stage1_dual_v1.1_charbonnier.json -d 0,2,3

  python inference.py \
  --dataset kaist \
  --checkpoint_path /data1/home/yyf/EVIF--/task_dual_stream/experiments/stage1_dual_restoration_v1/models/stage1_dual_restoration_v1/0117_190706/model_best.pth \
  --events_file_path /data1/yzj/KAIST_EVIF_data/evt_rec_h5_dataset/h5_files_validation.txt \
  --deblur_file_path /data1/yzj/KAIST_EVIF_data/infrare_deblur_h5_dataset_with_vis_gt_blur_newnew_thin_copy/h5_files_validation_full.txt \
  --output_folder "/data1/home/yyf/EVIF--/task_stage1_dual_restoration_v1 copy/output_v11" \
  --device 6 \
  --save_ir_diff

  conda run -n EVIF python inference.py \
  --dataset kaist \
  --checkpoint_path /data1/home/yyf/EVIF--/task_dual_stream/experiments/stage1_dual_restoration_v1/models/stage1_dual_restoration_v1/0117_190706/model_best.pth \
  --events_file_path /data1/yzj/KAIST_EVIF_data/evt_rec_h5_dataset/set00/Visible_V000/data.h5 \
  --deblur_file_path /data1/yzj/KAIST_EVIF_data/infrare_deblur_h5_dataset_with_vis_gt_blur_newnew_thin_copy/set00/LWIR_V000/data.h5 \
  --output_folder "/data1/home/yyf/EVIF--/task_stage1_dual_restoration_v1 copy/output_v11" \
  --device 6 \
  --save_ir_diff


  Saving checkpoint: experiments/stage1_dual_restoration_v1.1_charbonnier/models/stage1_dual_restoration_v1.1_charbonnier/0130_195311/checkpoint-epoch10.pth 

  python inference.py \
  --dataset kaist \
  --checkpoint_path "/data1/home/yyf/EVIF--/task_stage1_dual_restoration_v1 copy/experiments/stage1_dual_restoration_v1.1_charbonnier/models/stage1_dual_restoration_v1.1_charbonnier/0130_195311/model_best.pth" \
  --events_file_path /data1/yzj/KAIST_EVIF_data/evt_rec_h5_dataset/set00/Visible_V000/data.h5 \
  --deblur_file_path /data1/yzj/KAIST_EVIF_data/infrare_deblur_h5_dataset_with_vis_gt_blur_newnew_thin_copy/set00/LWIR_V000/data.h5 \
  --output_folder "/data1/home/yyf/EVIF--/task_stage1_dual_restoration_v1 copy/output_v11_charbonnier" \
  --device 6 \
  --save_ir_diff