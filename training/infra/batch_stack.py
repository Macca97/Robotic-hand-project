"""AWS Batch infrastructure for 6-DOF hand fine-tuning with GR00T N1.5.

Creates:
  - VPC with public/private subnets (or imports existing)
  - EFS file system for checkpoint persistence
  - ECR repository + CodeBuild for container images
  - Batch compute environment with GPU instances
  - Job queue and job definition
"""

from aws_cdk import (
    aws_ec2 as ec2,
    aws_batch as batch,
    aws_ecr as ecr,
    aws_iam as iam,
    aws_efs as efs,
    aws_ecs as ecs,
    aws_s3 as s3,
    Stack,
    CfnOutput,
    Duration,
    Size,
    RemovalPolicy,
)
from constructs import Construct
from codebuild_stack import CodeBuildStack


class BatchStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        vpc_id: str = None,
        efs_id: str = None,
        efs_sg_id: str = None,
        ecr_image_uri: str = None,
        dataset_bucket: str = None,
        s3_upload_uri: str = None,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ---- VPC ----
        if vpc_id:
            vpc = ec2.Vpc.from_lookup(self, "BatchVPC", vpc_id=vpc_id)
        else:
            vpc = ec2.Vpc(
                self, "BatchVPC",
                vpc_name="HandFinetuneVPC",
                max_azs=2,
                ip_addresses=ec2.IpAddresses.cidr("10.0.0.0/16"),
                nat_gateways=1,
                subnet_configuration=[
                    ec2.SubnetConfiguration(name="Public", subnet_type=ec2.SubnetType.PUBLIC),
                    ec2.SubnetConfiguration(name="Private", subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
                ],
            )
        self.vpc = vpc

        # ---- EFS ----
        if efs_id:
            efs_sg = ec2.SecurityGroup.from_security_group_id(self, "EfsSG", efs_sg_id, mutable=True)
            efs_fs = efs.FileSystem.from_file_system_attributes(
                self, "BatchEFS", file_system_id=efs_id, security_group=efs_sg,
            )
            self.efs_id = efs_id
            self.efs_sg_id = efs_sg_id
        else:
            efs_sg = ec2.SecurityGroup(self, "EfsSG", vpc=vpc, description="EFS + Batch instances")
            efs_fs = efs.FileSystem(
                self, "BatchEFS",
                file_system_name="HandFinetuneEFS",
                vpc=vpc, security_group=efs_sg,
                performance_mode=efs.PerformanceMode.GENERAL_PURPOSE,
                throughput_mode=efs.ThroughputMode.BURSTING,
            )
            self.efs_id = efs_fs.file_system_id
            self.efs_sg_id = efs_sg.security_group_id

        efs_sg.add_ingress_rule(peer=efs_sg, connection=ec2.Port.tcp(2049), description="NFS within SG")

        # ---- Container image ----
        if ecr_image_uri:
            repo_and_tag = ecr_image_uri.split("/")[-1]
            repo_name, tag = (repo_and_tag.split(":", 1) if ":" in repo_and_tag else (repo_and_tag, "latest"))
            repo = ecr.Repository.from_repository_name(self, "EcrRepo", repository_name=repo_name)
            container_image = ecs.ContainerImage.from_ecr_repository(repository=repo, tag=tag)
            codebuild_stack = None
        else:
            codebuild_stack = CodeBuildStack(self, "CodeBuild", ecr_repository_name="hand-finetune", use_stable=True)
            container_image = ecs.ContainerImage.from_ecr_repository(
                repository=codebuild_stack.ecr_repository, tag="latest",
            )
            ecr_image_uri = codebuild_stack.image_uri
        self.codebuild_stack = codebuild_stack

        # ---- Launch template (100 GiB root) ----
        launch_template = ec2.LaunchTemplate(
            self, "LaunchTemplate",
            launch_template_name="HandFinetuneLT",
            block_devices=[
                ec2.BlockDevice(
                    device_name="/dev/xvda",
                    volume=ec2.BlockDeviceVolume.ebs(100, delete_on_termination=True, volume_type=ec2.EbsDeviceVolumeType.GP3),
                )
            ],
        )

        # ---- Compute environment ----
        compute_env = batch.ManagedEc2EcsComputeEnvironment(
            self, "ComputeEnv",
            compute_environment_name="HandFinetuneCompute",
            vpc=vpc,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            launch_template=launch_template,
            security_groups=[efs_sg],
            instance_types=[
                ec2.InstanceType("g6e.2xlarge"),
                ec2.InstanceType("g6e.4xlarge"),
                ec2.InstanceType("g6e.8xlarge"),
                ec2.InstanceType("g6e.12xlarge"),
                ec2.InstanceType("g6e.48xlarge"),
            ],
            minv_cpus=0, maxv_cpus=192,
            instance_role=iam.Role(
                self, "InstanceRole",
                assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
                managed_policies=[
                    iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AmazonEC2ContainerServiceforEC2Role"),
                    iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
                ],
            ),
        )

        # ---- Job queue + definition ----
        job_queue = batch.JobQueue(
            self, "JobQueue",
            job_queue_name="HandFinetuneQueue",
            compute_environments=[batch.OrderedComputeEnvironment(compute_environment=compute_env, order=1)],
            priority=1,
        )

        job_role = iam.Role(self, "JobRole", assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"))

        # S3 permissions
        original_s3_upload_uri = s3_upload_uri
        checkpoint_bucket = None

        if dataset_bucket:
            job_role.add_to_policy(iam.PolicyStatement(actions=["s3:ListBucket"], resources=[f"arn:aws:s3:::{dataset_bucket}"]))
            job_role.add_to_policy(iam.PolicyStatement(actions=["s3:GetObject"], resources=[f"arn:aws:s3:::{dataset_bucket}/*"]))

        if not s3_upload_uri:
            checkpoint_bucket = s3.Bucket(
                self, "CheckpointBucket",
                block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
                encryption=s3.BucketEncryption.S3_MANAGED,
                enforce_ssl=True, versioned=True,
                removal_policy=RemovalPolicy.RETAIN,
            )
            s3_upload_uri = f"s3://{checkpoint_bucket.bucket_name}/hand/checkpoints"

        if checkpoint_bucket:
            checkpoint_bucket.grant_read_write(job_role)
        elif s3_upload_uri and s3_upload_uri.startswith("s3://"):
            remainder = s3_upload_uri[5:]
            bucket, prefix = (remainder.split("/", 1) if "/" in remainder else (remainder, ""))
            job_role.add_to_policy(iam.PolicyStatement(actions=["s3:ListBucket"], resources=[f"arn:aws:s3:::{bucket}"]))
            obj_res = f"arn:aws:s3:::{bucket}/{prefix}*" if prefix else f"arn:aws:s3:::{bucket}/*"
            job_role.add_to_policy(iam.PolicyStatement(
                actions=["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"],
                resources=[obj_res],
            ))

        if not dataset_bucket and not original_s3_upload_uri and not checkpoint_bucket:
            job_role.add_managed_policy(iam.ManagedPolicy.from_aws_managed_policy_name("AmazonS3ReadOnlyAccess"))

        efs_volume = batch.EcsVolume.efs(name="HandEFS", file_system=efs_fs, container_path="/mnt/efs")

        container_env = {"OUTPUT_DIR": "/mnt/efs/hand/checkpoints", "DATA_CONFIG": "hand_6dof_singlecam"}
        if s3_upload_uri:
            container_env["UPLOAD_TARGET"] = "s3"
            container_env["S3_UPLOAD_URI"] = s3_upload_uri

        job_def = batch.EcsJobDefinition(
            self, "JobDefinition",
            job_definition_name="HandFinetuneJob",
            container=batch.EcsEc2ContainerDefinition(
                self, "Container",
                image=container_image,
                memory=Size.gibibytes(64), cpu=8, gpu=1,
                job_role=job_role,
                environment=container_env,
                volumes=[efs_volume],
                linux_parameters=batch.LinuxParameters(self, "LinuxParams", shared_memory_size=Size.gibibytes(64)),
            ),
            timeout=Duration.hours(6),
        )

        # ---- Outputs ----
        CfnOutput(self, "VpcId", value=self.vpc.vpc_id)
        CfnOutput(self, "EFSFileSystemId", value=self.efs_id)
        CfnOutput(self, "EFSSecurityGroupId", value=self.efs_sg_id)
        CfnOutput(self, "ComputeEnvironmentName", value=compute_env.compute_environment_name)
        CfnOutput(self, "JobQueueName", value=job_queue.job_queue_name)
        CfnOutput(self, "JobDefinitionName", value=job_def.job_definition_name)
        CfnOutput(self, "EcrImageUri", value=ecr_image_uri)
        if s3_upload_uri:
            CfnOutput(self, "CheckpointS3Uri", value=s3_upload_uri)
        if codebuild_stack:
            CfnOutput(self, "CodeBuildProject", value=codebuild_stack.build_project.project_name)
