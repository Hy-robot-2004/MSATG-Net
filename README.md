# MSATG-Net code and data

Code and data for *MSATG-Net for Instance-Aware Robotic Grasping of Densely Stacked Deformable Objects*.

## Get the repository

Install Git LFS before cloning. Run the following commands from the cloned repository to retrieve the checkpoints.

~~~sh
git lfs install
git lfs pull
~~~

The data and checkpoints are organised at the documented paths in the repository. The weight files use Git LFS.

## MSA-DGCNN

**Model definition:** segmentation/model5.py  
**Training script:** segmentation/train5.py  
**Evaluation script:** segmentation/test_eval1.py  
**Checkpoint:** segmentation/weights/msa_dgcnn.pth  
**Data:** segmentation/processed_data, with 500 point clouds and fixed training, validation and test lists (350/100/50).

### Run the pretrained model

From the repository root, run the following command to evaluate the checkpoint on the 50 held-out scenes. The evaluator reports instance precision, recall, F1, mIoU, offset error, model complexity and forward-pass throughput.

~~~sh
python segmentation/test_eval1.py --model_path segmentation/weights/msa_dgcnn.pth --dataset sandbag --data_path segmentation/processed_data --split test --model msa_dgcnn --input_dim 3 --num_points 4096 --k_local 20 --k_global 50 --emb_dim 3 --use_ms True --use_att True --use_repsurf False --bandwidth 0.12 --seed 1
~~~

### Train MSA-DGCNN

The command below uses the settings in **segmentation/training_run_parameters.json**. Training writes a new run to **runs/msa_dgcnn**.

~~~sh
python segmentation/train5.py --exp_name runs/msa_dgcnn --dataset sandbag --data_dir segmentation/processed_data --model msa_dgcnn --input_dim 3 --num_points 4096 --k_local 20 --k_global 50 --emb_dim 3 --use_ms True --use_att True --use_repsurf False --batch_size 8 --epochs 50 --lr 0.001 --weight_decay 0.0001 --eval_bandwidth 0.12 --seed 1
~~~

The segmentation environment used PyTorch 2.11.0 with CUDA 12.8, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, THOP 0.1.1 and tqdm 4.67.3.

## Candidate selection

The ranking evaluation uses annotated point clouds from 30 real validation scenes. The per-scene predictions are in **candidate_selection/trd_export_A_30/scene_npz** and the instance-level orientation predictions are in **candidate_selection/trd_export_A_30/instance_predictions.csv**.

Run the following commands from the repository root with Python 3.10. Candidate selection runs on a CPU.

~~~sh
python -m pip install -r requirements-candidate-selection.txt
cd candidate_selection
python eval_joint_confidence.py --input_dir trd_export_A_30/scene_npz --output_dir joint_confidence_eval_A_30
python calc_selected_weighted_p50.py
~~~

The evaluation compares geometry-score-based, Topness-prioritized and joint-confidence-based selection. It uses a 0.02 m global NMS radius for all three strategies. The scripts write the scene-level scores, aggregate selection scores and weighted orientation metrics to **candidate_selection/joint_confidence_eval_A_30**. The reference CSVs for Table 3 and Figure S3 are in **candidate_selection/reference**. The evaluation reproduces 90 scene-strategy records and the two three-row summaries.

## TRD-Net prediction export

The TRD-Net model, 120 annotated real scenes, 30-scene evaluation list and epoch-490 checkpoint are under **trdnet**. Use Python 3.10, PyTorch 2.11.0 with CUDA 12.8 and NumPy 2.2.6. To regenerate the archived predictions, run the following commands from the root of a working copy.

~~~sh
cd trdnet
python export_trd_instance2.py --data_root training_data_real --checkpoint checkpoints/stage2b_real_epoch_490.pth --val_list table3_validation_scenes.txt --split val --output_dir ../candidate_selection/trd_export_A_30 --num_points 4096 --k_local 20 --k_global 50 --top_k 10 --nms_radius 0.05 --aggregate_fraction 0.2 --vis 0 --device cuda
~~~

The 30 regenerated prediction files matched the archived arrays element by element. The exporter's 0.05 m radius controls its candidate diagnostics. After export, run the candidate-selection commands above to generate the metrics.

**trdnet/training_log.txt** documents the training sequence leading to the epoch-490 checkpoint. It records 250 epochs of simulation pretraining, 40 epochs of frozen real-domain adaptation and 200 epochs of unfrozen real-domain fine-tuning.

## Dataset and checkpoint paths

The commands load the datasets and checkpoints from the following paths relative to the repository root.

| Content | Path |
| --- | --- |
| Simulated segmentation data and split lists | **segmentation/processed_data** |
| Segmentation checkpoints | **segmentation/weights** |
| Annotated real grasp scenes | **trdnet/training_data_real** |
| TRD-Net checkpoint | **trdnet/checkpoints** |
| Archived prediction exports for candidate selection | **candidate_selection/trd_export_A_30** |

## File inventory

**file_inventory.csv** lists the file paths, sizes and SHA-256 checksums. Keep the supplied directory structure when running the scripts.
