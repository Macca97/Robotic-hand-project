#!/usr/bin/env python3
"""CDK application for the 6-DOF hand fine-tuning infrastructure.

Deploys:
  - AWS Batch compute environment (GPU instances)
  - EFS for checkpoint persistence
  - ECR + CodeBuild for container image management
  - Job queue and job definition for training runs
"""

import os
from aws_cdk import App, Environment
from batch_stack import BatchStack

app = App()

env = Environment(
    account=os.getenv("CDK_DEFAULT_ACCOUNT"),
    region=os.getenv("CDK_DEFAULT_REGION", "us-west-2"),
)

# Optional: import existing resources via context or env vars
ctx_vpc_id = app.node.try_get_context("vpc_id") or os.getenv("VPC_ID")
ctx_efs_id = app.node.try_get_context("efs_id") or os.getenv("EFS_ID")
ctx_efs_sg_id = app.node.try_get_context("efs_sg_id") or os.getenv("EFS_SG_ID")
ctx_ecr_image_uri = app.node.try_get_context("ecr_image_uri") or os.getenv("ECR_IMAGE_URI")
ctx_dataset_bucket = app.node.try_get_context("dataset_bucket") or os.getenv("DATASET_BUCKET")
ctx_s3_upload_uri = app.node.try_get_context("s3_upload_uri") or os.getenv("S3_UPLOAD_URI")

BatchStack(
    app,
    "HandFinetuneStack",
    env=env,
    vpc_id=ctx_vpc_id,
    efs_id=ctx_efs_id,
    efs_sg_id=ctx_efs_sg_id,
    ecr_image_uri=ctx_ecr_image_uri,
    dataset_bucket=ctx_dataset_bucket,
    s3_upload_uri=ctx_s3_upload_uri,
)

app.synth()
