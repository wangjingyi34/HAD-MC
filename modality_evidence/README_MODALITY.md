# Qwen4 video and readout-recovery evidence

The records accompany Appendices P and Q. The synthetic video probe includes 48 ordered prompts and 29 distinct four-second source clips. The generator and exact MP4 inputs are provided. The serving collector sends real video bytes to the multimodal endpoint. The no-video control sends the same prompt to the native endpoint after the video runs. The video runs compare one BW1101 per condition with matched vLLM/Triton settings. The state codec only affects GDN decode after prefill. Active payload excludes native state workspace. Response timing is descriptive with fixed device assignments.

The paired language run uses the same SSRA row plan with the calibrated adapter disabled and enabled. The run records identify both endpoints and the on archive includes gain application events for all 30 layers. The matched development and held-out inputs, calibrated gain file and original row masks are shared with the earlier precision-plan experiment.

Extract the anonymous software and data archives into the same location. Run from the resulting \`HAD-MC_Anonymous_Supplementary\` root:

\`\`\`bash
python3 hadmc3/verify_acl_claims.py
python3 ssra_joint_study/score_study.py
python3 ssra_joint_study/score_kd_ablation.py
python3 modality_evidence/score_video.py
python3 modality_evidence/score_kd_serving.py
\`\`\`

\`make_video_cases.py\` takes Pillow and an FFmpeg executable with libx264. Encoder versions can change the file bytes. Use the shipped MP4s when verifying the recorded video SHA-256 hashes. The verification scripts require only Python's standard library. The local endpoint collectors operate on the same research containerd environment described by the serving scripts and do not require an external inference endpoint.
