"""CodeBuild construct for building the hand fine-tuning container image.

Creates ECR repository, CodeBuild project, and auto-triggers builds on deploy.
"""

import os
from aws_cdk import (
    aws_codebuild as codebuild,
    aws_ecr as ecr,
    aws_iam as iam,
    aws_s3_assets as s3_assets,
    custom_resources as cr,
    CfnOutput,
    RemovalPolicy,
    Duration,
)
from constructs import Construct


class CodeBuildStack(Construct):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        ecr_repository_name: str = "hand-finetune",
        use_stable: bool = True,
    ) -> None:
        super().__init__(scope, construct_id)

        # ECR repository
        ecr_repo = ecr.Repository(
            self, "EcrRepo",
            repository_name=ecr_repository_name,
            removal_policy=RemovalPolicy.RETAIN,
            image_scan_on_push=True,
            lifecycle_rules=[ecr.LifecycleRule(description="Keep last 10", max_image_count=10, rule_priority=1)],
        )

        # Source code asset (training/ directory)
        asset_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        source_asset = s3_assets.Asset(
            self, "SourceAsset",
            path=asset_path,
            exclude=[".git", "*.pyc", "__pycache__", "cdk.context.json", ".venv", "cdk.out", "infra/.cdk.staging"],
        )

        # CodeBuild project
        build_project = codebuild.Project(
            self, "ContainerBuild",
            project_name="HandFinetuneContainerBuild",
            description="Build hand fine-tuning container and push to ECR",
            source=codebuild.Source.s3(bucket=source_asset.bucket, path=source_asset.s3_object_key),
            environment=codebuild.BuildEnvironment(
                build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                compute_type=codebuild.ComputeType.LARGE,
                privileged=True,
            ),
            build_spec=codebuild.BuildSpec.from_source_filename("infra/buildspec.yml"),
            environment_variables={
                "ECR_REPOSITORY_NAME": codebuild.BuildEnvironmentVariable(value=ecr_repository_name),
                "USE_STABLE": codebuild.BuildEnvironmentVariable(value="true" if use_stable else "false"),
                "IMAGE_TAG": codebuild.BuildEnvironmentVariable(value="latest"),
            },
            timeout=Duration.hours(2),
            cache=codebuild.Cache.local(codebuild.LocalCacheMode.DOCKER_LAYER, codebuild.LocalCacheMode.CUSTOM),
        )

        # Permissions
        ecr_repo.grant_pull_push(build_project.role)
        source_asset.grant_read(build_project.role)
        build_project.role.add_to_policy(
            iam.PolicyStatement(actions=["ecr:GetAuthorizationToken"], resources=["*"])
        )

        # Auto-trigger build on deploy
        trigger = cr.AwsCustomResource(
            self, "AutoTriggerBuild",
            policy=cr.AwsCustomResourcePolicy.from_sdk_calls(resources=cr.AwsCustomResourcePolicy.ANY_RESOURCE),
            timeout=Duration.minutes(5),
            on_create=cr.AwsSdkCall(
                service="CodeBuild", action="startBuild",
                parameters={"projectName": build_project.project_name},
                physical_resource_id=cr.PhysicalResourceId.of(f"{build_project.project_name}-{source_asset.s3_object_key}"),
            ),
            on_update=cr.AwsSdkCall(
                service="CodeBuild", action="startBuild",
                parameters={"projectName": build_project.project_name},
                physical_resource_id=cr.PhysicalResourceId.of(f"{build_project.project_name}-{source_asset.s3_object_key}"),
            ),
            install_latest_aws_sdk=True,
        )
        trigger.node.add_dependency(build_project)

        # Outputs
        CfnOutput(self, "BuildCommand", value=f"aws codebuild start-build --project-name {build_project.project_name}")
        CfnOutput(self, "EcrRepoUri", value=ecr_repo.repository_uri)

        self.ecr_repository = ecr_repo
        self.build_project = build_project
        self.image_uri = f"{ecr_repo.repository_uri}:latest"
