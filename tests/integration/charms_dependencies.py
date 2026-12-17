"""Charms dependencies for tests."""

from charmed_kubeflow_chisme.testing import CharmSpec

KUBEFLOW_PROFILES = CharmSpec(charm="kubeflow-profiles", channel="latest/edge", trust=True)
KUBEFLOW_ROLES = CharmSpec(charm="kubeflow-roles", channel="latest/edge", trust=True)
ISTIO_K8S = CharmSpec(charm="istio-k8s", channel="1.31/stable", trust=True)
