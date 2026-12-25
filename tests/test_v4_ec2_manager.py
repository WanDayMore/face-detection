"""Phase 20.1 Unit, Smoke & Integration Tests: EC2ComputeManager AZ-aware Spot cascade & orphan cleanup."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest

from face_pipeline.cloud.aws_config import cloudwatch_terminate_arn
from face_pipeline.cloud.ec2_manager import (
    CLOUDWATCH_ALARM_PREFIX,
    EPHEMERAL_TAG_KEY,
    EPHEMERAL_TAG_VALUE,
    CapacityFallbackRequiredError,
    EC2ComputeManager,
)
from face_pipeline.config import AWSConfig
from face_pipeline.storage.schemas import SpotTierQuote


class _FakeClientError(Exception):
    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.response = {"Error": {"Code": code, "Message": message or code}}


class _FakeEC2:
    def __init__(
        self,
        *,
        fail_types: dict[str, str] | None = None,
        sg_inbound: list[dict[str, Any]] | None = None,
        existing_ephemeral: list[dict[str, Any]] | None = None,
    ) -> None:
        self.fail_types = fail_types or {}
        self.sg_inbound = sg_inbound if sg_inbound is not None else []
        self.existing_ephemeral = existing_ephemeral or []
        self.run_calls: list[dict[str, Any]] = []
        self.terminated_ids: list[str] = []
        self._counter = 0

    def describe_security_groups(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "SecurityGroups": [
                {
                    "GroupId": kwargs["GroupIds"][0],
                    "IpPermissions": list(self.sg_inbound),
                }
            ]
        }

    def run_instances(self, **kwargs: Any) -> dict[str, Any]:
        self.run_calls.append(kwargs)
        itype = kwargs["InstanceType"]
        market = kwargs.get("InstanceMarketOptions", {}).get("MarketType", "on_demand")
        key = f"{itype}:{market}"
        if key in self.fail_types:
            raise _FakeClientError(self.fail_types[key])
        if itype in self.fail_types:
            raise _FakeClientError(self.fail_types[itype])

        self._counter += 1
        iid = f"i-0fp20{self._counter:06d}"
        az = kwargs.get("Placement", {}).get("AvailabilityZone", "ap-northeast-2a")
        return {
            "Instances": [
                {
                    "InstanceId": iid,
                    "InstanceType": itype,
                    "Placement": {"AvailabilityZone": az},
                }
            ]
        }

    def terminate_instances(self, **kwargs: Any) -> dict[str, Any]:
        ids = list(kwargs.get("InstanceIds", []))
        self.terminated_ids.extend(ids)
        return {
            "TerminatingInstances": [
                {"InstanceId": iid, "CurrentState": {"Name": "shutting-down"}} for iid in ids
            ]
        }

    def describe_instances(self, **kwargs: Any) -> dict[str, Any]:
        return {"Reservations": [{"Instances": list(self.existing_ephemeral)}]}


class _FakeCloudWatch:
    def __init__(self) -> None:
        self.put_alarms: list[dict[str, Any]] = []
        self.deleted_alarms: list[str] = []

    def put_metric_alarm(self, **kwargs: Any) -> dict[str, Any]:
        self.put_alarms.append(kwargs)
        return {}

    def delete_alarms(self, **kwargs: Any) -> dict[str, Any]:
        self.deleted_alarms.extend(kwargs.get("AlarmNames", []))
        return {}


class _FakeSSM:
    def get_parameter(self, **kwargs: Any) -> dict[str, Any]:
        return {"Parameter": {"Value": "ami-0resolvedssm20"}}


def _sample_quotes() -> list[SpotTierQuote]:
    return [
        SpotTierQuote(
            instance_type="g6.2xlarge",
            gpu_name="NVIDIA L4",
            vcpus=8,
            ram_gb=32,
            vram_gb=24,
            nvme_gb=450,
            available_azs=["ap-northeast-2a", "ap-northeast-2c"],
            cheapest_az="ap-northeast-2c",
            spot_usd_hr=0.57,
            spot_php_hr=33.06,
            ondemand_usd_hr=1.202,
            ondemand_php_hr=69.72,
        ),
        SpotTierQuote(
            instance_type="g6.xlarge",
            gpu_name="NVIDIA L4",
            vcpus=4,
            ram_gb=16,
            vram_gb=24,
            nvme_gb=250,
            available_azs=["ap-northeast-2a"],
            cheapest_az="ap-northeast-2a",
            spot_usd_hr=0.47,
            spot_php_hr=27.26,
            ondemand_usd_hr=0.9896,
            ondemand_php_hr=57.40,
        ),
        SpotTierQuote(
            instance_type="g4dn.2xlarge",
            gpu_name="NVIDIA T4",
            vcpus=8,
            ram_gb=32,
            vram_gb=16,
            nvme_gb=225,
            available_azs=["ap-northeast-2a"],
            cheapest_az="ap-northeast-2a",
            spot_usd_hr=0.325,
            spot_php_hr=18.85,
            ondemand_usd_hr=0.925,
            ondemand_php_hr=53.65,
        ),
    ]


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


def test_spot_cascade_fallback_imds_v2_ebs_delete_and_ondemand_guard() -> None:
    cfg = AWSConfig(
        region="ap-northeast-2",
        s3_bucket="fp-seoul-test",
        security_group_id="sg-0zeroinbound",
        iam_instance_profile="face-pipeline-gpu-worker-profile",
        instance_cascade=["g6.2xlarge", "g6.xlarge", "g4dn.2xlarge"],
        use_spot=True,
        require_fallback_confirmation=False,
        allow_ondemand_fallback=False,
    )
    ec2 = _FakeEC2(fail_types={"g6.2xlarge:spot": "InsufficientInstanceCapacity"})
    cw = _FakeCloudWatch()
    mgr = EC2ComputeManager(cfg, ec2_client=ec2, cw_client=cw, ssm_client=_FakeSSM())

    state = mgr.launch_session(
        project_id="proj_demo",
        session_id="sess_unit01",
        tailscale_auth_key="tskey-auth-ephemeral-test",
        tier_quotes=_sample_quotes(),
    )

    # g6.2xlarge failed in both AZs (2c, 2a) -> cascaded cleanly to g6.xlarge Spot
    assert state.instance_type == "g6.xlarge"
    assert state.market_type == "spot"
    assert state.availability_zone == "ap-northeast-2a"
    assert state.hourly_usd == pytest.approx(0.47, abs=1e-4)
    assert state.hourly_php == pytest.approx(27.26, abs=0.05)

    # Verify RunInstances safety properties on the successful call
    last_call = ec2.run_calls[-1]
    assert last_call["InstanceInitiatedShutdownBehavior"] == "terminate"
    assert last_call["MetadataOptions"]["HttpTokens"] == "required"
    assert last_call["BlockDeviceMappings"][0]["Ebs"]["DeleteOnTermination"] is True
    assert last_call["InstanceMarketOptions"]["MarketType"] == "spot"
    assert last_call["SecurityGroupIds"] == ["sg-0zeroinbound"]
    assert last_call["IamInstanceProfile"] == {"Name": "face-pipeline-gpu-worker-profile"}

    # Verify CloudWatch dead-man's-switch alarm attached with Seoul terminate ARN
    assert len(cw.put_alarms) == 1
    alarm = cw.put_alarms[0]
    assert alarm["AlarmName"] == f"{CLOUDWATCH_ALARM_PREFIX}{state.instance_id}"
    assert alarm["AlarmActions"] == [cloudwatch_terminate_arn("ap-northeast-2")]
    assert alarm["Threshold"] == 5.0
    assert alarm["Period"] == 300
    assert alarm["EvaluationPeriods"] == 3

    # On-Demand guard: when ALL Spot tiers fail and allow_ondemand_fallback=False, raise!
    ec2_exhausted = _FakeEC2(
        fail_types={
            "g6.2xlarge:spot": "InsufficientInstanceCapacity",
            "g6.xlarge:spot": "InsufficientInstanceCapacity",
            "g4dn.2xlarge:spot": "SpotMaxPriceTooLow",
        }
    )
    mgr_blocked = EC2ComputeManager(cfg, ec2_client=ec2_exhausted, cw_client=cw, ssm_client=_FakeSSM())
    with pytest.raises(RuntimeError, match="On-Demand fallback is disabled"):
        mgr_blocked.launch_session(tier_quotes=_sample_quotes())

    # Opt-in On-Demand fallback succeeds when allow_ondemand_fallback=True
    cfg_opt_in = cfg.model_copy(update={"allow_ondemand_fallback": True})
    mgr_opt_in = EC2ComputeManager(cfg_opt_in, ec2_client=ec2_exhausted, cw_client=cw, ssm_client=_FakeSSM())
    od_state = mgr_opt_in.launch_session(tier_quotes=_sample_quotes())
    assert od_state.market_type == "on_demand"
    assert od_state.instance_type == "g6.2xlarge"


def test_zero_inbound_sg_enforcement_and_orphan_cleanup() -> None:
    cfg = AWSConfig(
        region="ap-northeast-1",
        s3_bucket="fp-tokyo-test",
        security_group_id="sg-bad-open-ssh",
    )
    bad_ec2 = _FakeEC2(sg_inbound=[{"IpProtocol": "tcp", "FromPort": 22, "ToPort": 22}])
    mgr = EC2ComputeManager(cfg, ec2_client=bad_ec2, cw_client=_FakeCloudWatch(), ssm_client=_FakeSSM())
    with pytest.raises(ValueError, match="0 inbound rules"):
        mgr.launch_session(tier_quotes=_sample_quotes())

    # Orphan scanner & cleanup (respecting exclude_instance_ids)
    orphan_ec2 = _FakeEC2(
        existing_ephemeral=[
            {
                "InstanceId": "i-orphan-1",
                "InstanceType": "g6.2xlarge",
                "State": {"Name": "running"},
                "Placement": {"AvailabilityZone": "ap-northeast-1a"},
                "Tags": [
                    {"Key": EPHEMERAL_TAG_KEY, "Value": EPHEMERAL_TAG_VALUE},
                    {"Key": "face-pipeline:session", "Value": "sess_old"},
                ],
            },
            {
                "InstanceId": "i-active-2",
                "InstanceType": "g6.xlarge",
                "State": {"Name": "running"},
                "Placement": {"AvailabilityZone": "ap-northeast-1c"},
                "Tags": [
                    {"Key": EPHEMERAL_TAG_KEY, "Value": EPHEMERAL_TAG_VALUE},
                    {"Key": "face-pipeline:session", "Value": "sess_cur"},
                ],
            },
        ]
    )
    cw = _FakeCloudWatch()
    mgr_clean = EC2ComputeManager(cfg, ec2_client=orphan_ec2, cw_client=cw, ssm_client=_FakeSSM())
    terminated = mgr_clean.cleanup_orphans(exclude_instance_ids={"i-active-2"})
    assert terminated == ["i-orphan-1"]
    assert orphan_ec2.terminated_ids == ["i-orphan-1"]
    assert cw.deleted_alarms == [f"{CLOUDWATCH_ALARM_PREFIX}i-orphan-1"]


# ---------------------------------------------------------------------------
# Smoke Test: Dry-run launch_session & UserData bootstrap script verification
# ---------------------------------------------------------------------------


def test_launch_session_dry_run_userdata_smoke() -> None:
    cfg = AWSConfig(
        region="ap-northeast-2",
        s3_bucket="fp-seoul-smoke",
        golden_ami_id="ami-0golden999",
        max_session_budget_php=150.0,
        idle_terminate_sec=120,
    )
    ec2 = _FakeEC2()
    cw = _FakeCloudWatch()
    mgr = EC2ComputeManager(cfg, ec2_client=ec2, cw_client=cw, ssm_client=_FakeSSM())

    state = mgr.launch_session(
        project_id="proj_smoke",
        session_id="sess_smoke",
        tailscale_auth_key="tskey-auth-smoke",
        tier_quotes=_sample_quotes(),
        dry_run=True,
    )
    assert state.instance_id is not None
    assert len(cw.put_alarms) == 0  # dry_run does not create alarms

    user_data = ec2.run_calls[0]["UserData"]
    assert "mount-nvme-scratch.sh /mnt/nvme_scratch" in user_data
    assert "tailscale up --authkey=tskey-auth-smoke --hostname=fp-gpu-sess_smoke --accept-routes=false" in user_data
    assert "--workspace /mnt/nvme_scratch/workspace --backend aws --target aws --device cuda" in user_data
    assert "trap cleanup_and_halt EXIT" in user_data
    assert "FACE_PIPELINE_MAX_BUDGET_PHP=150.00" in user_data


# ---------------------------------------------------------------------------
# Integration Test: Launch -> Live PHP Cost Tracking -> Terminate -> Alarm Cleanup
# ---------------------------------------------------------------------------


def test_full_ec2_session_lifecycle_cost_and_cleanup() -> None:
    cfg = AWSConfig(
        region="ap-northeast-2",
        s3_bucket="fp-seoul-int",
        golden_ami_id="ami-0golden123",
        php_per_usd=58.0,
    )
    ec2 = _FakeEC2()
    cw = _FakeCloudWatch()
    mgr = EC2ComputeManager(cfg, ec2_client=ec2, cw_client=cw, ssm_client=_FakeSSM())

    state = mgr.launch_session(
        project_id="proj_int",
        session_id="sess_int",
        tailscale_auth_key="tskey-int",
        tier_quotes=_sample_quotes(),
    )
    assert state.instance_id is not None
    assert len(cw.put_alarms) == 1

    # Simulate 30 minutes of compute on g6.2xlarge Spot ($0.57/hr -> $0.285 -> PHP 16.53)
    started_dt = datetime.fromisoformat(state.started_at or "")
    later = started_dt + timedelta(minutes=30)
    updated = mgr.refresh_session_cost(state, now=later)
    assert updated.elapsed_sec == pytest.approx(1800.0, abs=0.5)
    assert updated.estimated_cost_usd == pytest.approx(0.285, abs=0.001)
    assert updated.estimated_cost_php == pytest.approx(16.53, abs=0.1)

    # Terminate and confirm both EC2 instance and CloudWatch alarm are cleaned up
    term_info = mgr.terminate_instance(state.instance_id, reason="completed")
    assert term_info["instance_id"] == state.instance_id
    assert ec2.terminated_ids == [state.instance_id]
    assert cw.deleted_alarms == [f"{CLOUDWATCH_ALARM_PREFIX}{state.instance_id}"]


def test_v41_fallback_confirmation_gate_and_direct_dedicated_ondemand() -> None:
    cfg = AWSConfig(
        region="ap-northeast-2",
        s3_bucket="fp-seoul-v41",
        golden_ami_id="ami-0golden41",
        preferred_instance_type="g6.2xlarge",
        use_spot=True,
        require_fallback_confirmation=True,
    )
    ec2 = _FakeEC2(fail_types={"g6.2xlarge:spot": "InsufficientInstanceCapacity"})
    mgr = EC2ComputeManager(cfg, ec2_client=ec2, cw_client=_FakeCloudWatch(), ssm_client=_FakeSSM())

    # 1. Default require_fallback_confirmation=True raises structured error (NEVER silently drops to g6.xlarge!)
    with pytest.raises(CapacityFallbackRequiredError) as exc_info:
        mgr.launch_session(tier_quotes=_sample_quotes())

    err = exc_info.value
    assert err.requested_tier == "g6.2xlarge"
    assert err.requested_market == "spot"
    assert all(c["InstanceType"] == "g6.2xlarge" for c in ec2.run_calls)
    opt_pairs = [(o["instance_type"], o["market_type"]) for o in err.fallback_options]
    assert ("g5.2xlarge", "spot") in opt_pairs
    assert ("g6.2xlarge", "on_demand") in opt_pairs
    assert ("g6.xlarge", "spot") in opt_pairs

    # 2. User confirms Dedicated g6.2xlarge On-Demand override -> launches On-Demand directly!
    ec2_od = _FakeEC2(fail_types={"g6.2xlarge:spot": "InsufficientInstanceCapacity"})
    mgr_od = EC2ComputeManager(cfg, ec2_client=ec2_od, cw_client=_FakeCloudWatch(), ssm_client=_FakeSSM())
    od_state = mgr_od.launch_session(
        tier_quotes=_sample_quotes(),
        instance_type_override="g6.2xlarge",
        market_type_override="on_demand",
    )
    assert od_state.instance_type == "g6.2xlarge"
    assert od_state.market_type == "on_demand"
    assert len(ec2_od.run_calls) == 1
    assert "InstanceMarketOptions" not in ec2_od.run_calls[0]

    # 3. Dedicated On-Demand Compute Mode (use_spot=False) launches On-Demand directly without trying Spot
    cfg_dedicated = cfg.model_copy(update={"use_spot": False})
    ec2_direct = _FakeEC2(fail_types={"g6.2xlarge:spot": "InsufficientInstanceCapacity"})
    mgr_direct = EC2ComputeManager(
        cfg_dedicated, ec2_client=ec2_direct, cw_client=_FakeCloudWatch(), ssm_client=_FakeSSM()
    )
    direct_state = mgr_direct.launch_session(tier_quotes=_sample_quotes())
    assert direct_state.instance_type == "g6.2xlarge"
    assert direct_state.market_type == "on_demand"
    assert len(ec2_direct.run_calls) == 1
