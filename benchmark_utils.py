from n1_02b.contract import AnchorBox


def as_anchor(row, scene_token=None):
    return AnchorBox(scene_token or row["scene_token"], row["frame_index"], row["sample_token"],
                     row["timestamp_us"], row["track_id"], tuple(row["center_xyz"]),
                     tuple(row["size_wlh"]), tuple(row["rotation_wxyz"]))
