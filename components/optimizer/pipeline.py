"""Compile the optimizer pipeline with KFP 2.16 and its Kubernetes extension."""

from kfp import dsl, kubernetes


@dsl.container_component
def optimize_export(launcher_image: str, sandbox_image: str, gateway: str, workspace: str,
                    selected_pattern: dsl.OutputPath(str), trial: str = "autonomous"):
    return dsl.ContainerSpec(
        image=str(launcher_image),
        command=["python3", "/opt/optimizer/launcher.py"],
        args=["--image", sandbox_image, "--gateway", gateway, "--workspace", workspace,
              "--selected", selected_pattern, "--trial", trial],
    )


@dsl.pipeline(name="optimize-exported-rag-pattern")
def optimizer_pipeline(claim: str, launcher_image: str, sandbox_image: str, gateway: str,
                       gateway_secret: str, workspace: str = "default", maas_secret: str = "maas",
                       milvus_secret: str = "milvus", trial: str = "autonomous"):
    task = optimize_export(launcher_image=launcher_image, sandbox_image=sandbox_image,
                           gateway=gateway, workspace=workspace, trial=trial)
    task.set_caching_options(False)
    kubernetes.mount_pvc(task, claim, "/transfer")
    kubernetes.use_secret_as_volume(task, gateway_secret, "/connections/gateway")
    kubernetes.use_secret_as_volume(task, maas_secret, "/connections/maas")
    kubernetes.use_secret_as_volume(task, milvus_secret, "/connections/milvus")
