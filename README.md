# Trainer

## Overview

This repository hosts the Kubernetes Trainer for Kubeflow training jobs.
It bundles the DeepSpeed, MLX and PyTorch distributed training runtimes.

## Description

The [Kubeflow Trainer][1] provides Kubernetes custom resources to run distributed or
non-distributed training jobs, such as TFJobs and PytorchJobs. The Training Operator in this
repository is a Python script which wraps the latest released Kubeflow Training Operator
[manifests][2], providing lifecycle management and handling events (install, upgrade, integrate,
remove). It is one of the [Charmed Kubeflow][3] operators.

## Usage

While it is possible to deploy the Training Operator as a standalone operator, it works best when
deployed alongside other components included in the Kubeflow bundle. For installation steps, please
refer to the [installation][4] guide.

### Istio integration

The charm supports standalone operation or Istio ambient through the `service-mesh`
relation. Legacy Istio sidecar mode is not supported. All bundled training runtime pod
templates opt out of the ambient dataplane with `istio.io/dataplane-mode: none` so that
distributed training pods can communicate directly.

Before upgrading a legacy sidecar installation, complete active training jobs and disable
namespace-level sidecar injection, including `istio-injection=enabled` or injection-enabled
`istio.io/rev` labels. Remove any other legacy sidecar-injection settings on your workloads.
Removing the charm's injection opt-outs does not disable namespace-level injection.
The charm does not automatically change namespace settings, remove injected sidecars, or
restart existing workloads; recreate affected pods or jobs as part of your migration.

### Upgrading to Trainer v2.4

Before upgrading, allow suspended `TrainJob`s that use the MPI plugin (including DeepSpeed and MLX
runtimes) to complete. They may fail to resume after the upgrade because v2.4 adds PRTE environment
variables that cannot be applied to an existing immutable JobSet. If an affected job is still
suspended after upgrading, recreate it.
See the [pinned v2.4.0 release notes](https://github.com/kubeflow/trainer/blob/a7b05c24ff0f145368529b5d180c223baf965ef5/CHANGELOG/CHANGELOG-2.4.md).

The charm no longer ships the legacy `mpi-distributed` runtime or its example. Use the upstream
DeepSpeed or MLX runtimes for MPI-based training. Existing `mpi-distributed` runtimes are not
automatically deleted on upgrade; after migrating their jobs, remove the old runtime with
`kubectl delete clustertrainingruntime mpi-distributed`.

The charm no longer installs or manages LeaderWorkerSet (LWS), including its CRD and
webhooks. Before upgrading, complete workloads that use LWS and manually migrate or remove
the existing LWS installation. Coordinate any handoff with the owner of the cluster-wide
LWS CRD and webhooks; deleting the CRD deletes its LeaderWorkerSet resources. Do not remove
the LWS webhook Service while the CRD conversion or admission webhooks still reference it.
Resources left behind are not automatically removed by the upgrade.

The upstream [distributed data cache](https://trainer.kubeflow.org/en/latest/user-guides/data-cache.html)
requires LWS and additional resources that this charm does not provide.

### Kubeflow SDK version discovery

The charm creates the `kubeflow-trainer-public` ConfigMap in the Juju model namespace.
The Kubeflow SDK looks for it in `kubeflow-system` by default. If the model namespace
differs, set `KUBEFLOW_SYSTEM_NAMESPACE` in the SDK process to the model namespace.
The reported version is the bundled Trainer manifest version; it does not detect a
custom controller image. Only one Trainer application per model namespace is supported.

[1]: https://www.kubeflow.org/docs/components/trainer/
[2]: https://github.com/kubeflow/manifests/tree/master/applications/trainer
[3]: https://github.com/canonical/bundle-kubeflow
[4]: https://charmed-kubeflow.io/docs/install


### GPU support

To run `TrainJob` with the `torch-distributed` runtime on NVIDIA GPUs, the cluster needs the
`nvidia` `RuntimeClass` (for example, from the NVIDIA GPU Operator). The charm does not set it by
default, so that the runtime also works on clusters without GPUs. Enable it by patching the
`ClusterTrainingRuntime`:

```bash
kubectl patch clustertrainingruntime torch-distributed --type=json -p='[
  {"op":"add","path":"/spec/template/spec/replicatedJobs/0/template/spec/template/spec/runtimeClassName","value":"nvidia"}
]'
```

Then request GPUs when submitting the job with the Kubeflow SDK:

```python
job_name = client.train(
    trainer=CustomTrainer(
        func=train_fashion_mnist_gpu,
        # Number of PyTorch nodes for distributed training.
        num_nodes=1,
        # Resources for each PyTorch node.
        resources_per_node={
            "cpu": 3,
            "memory": "8Gi",
            "nvidia.com/gpu": 1,
        },
    ),
)
```