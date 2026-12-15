"""Optional local video with explicit human attestation of identity and timing."""

from pathlib import Path

from .store import digest, read, require


def matched_video(cache: Path, info: dict):
    sidecar = cache / "video" / Path(info["file"]).with_suffix(".json")
    if not sidecar.is_file():
        return None
    item = read(sidecar)
    require(
        item["recording_id"] == info["id"]
        and item["pose_sha256"] == info["sha"]
        and item["frame_origin"] == 0
        and item["fps"] == 30
        and item.get("alignment_notes", "").strip()
        and item.get("reviewer", "").strip()
        and item.get("sync_verified") is True,
        "Video mapping requires identity, zero origin and verified synchronization",
    )
    path = sidecar.with_suffix(".mp4")
    require(digest(path) == item["video_sha256"], "Video checksum mismatch")
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        require(
            cap.isOpened()
            and abs(cap.get(cv2.CAP_PROP_FPS) - 30) < 0.001
            and int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1024
            and int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 570
            and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == info["frames"],
            "Video clock, length or dimensions disagree",
        )
        for k in [0, info["frames"] // 2, info["frames"] - 1]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            require(
                cap.read()[0] and abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - (k + 1)) < 0.5,
                "Cannot seek aligned video",
            )
    finally:
        cap.release()
    return path
