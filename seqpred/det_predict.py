"""在 4090 上对 perc5_v3 的 395 个测试样本跑 YOLOv8-seg，回传多边形。

输出 /root/autodl-tmp/det_pred.npz：
    sid    [S]        样本 id 字符串数组
    frame  [K]        帧号
    view   [K]        视角号
    poly   [K]        变长多边形（每项 float32 [n,2]，像素坐标）
    conf   [K]        置信度
    cls    [K]        类别（本项目恒为 0）

本机随后用 seg.npz 的 GT 实例图算 IoU / 漏检率 / 块数一致率。
"""
import argparse
import io
import tarfile
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


def masks_to_polys(res, conf_thr):
    """把 ultralytics 单张图的 mask 结果转成多边形列表。

    用 cv2.findContours 拿外轮廓，只保留面积最大的那条；近似度放宽，
    因为下游要拿多边形做凸包拟合，过密的顶点没有好处。
    """
    import cv2
    out = []
    if res.masks is None:
        return out
    m = res.masks.data.cpu().numpy()          # [n, h, w] float 0/1（已按原图缩放）
    b = res.boxes.conf.cpu().numpy()
    for i in range(m.shape[0]):
        if b[i] < conf_thr:
            continue
        u8 = (m[i] > 0.5).astype(np.uint8)
        cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            out.append((np.zeros((0, 2), np.float32), float(b[i])))
            continue
        c = max(cnts, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).astype(np.float32)
        out.append((c, float(b[i])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tar', default='/root/autodl-tmp/det_eval_views.tar')
    ap.add_argument('--weights', default='/root/autodl-tmp/yolrun/seg_v1/weights/best.pt')
    ap.add_argument('--out', default='/root/autodl-tmp/det_pred.npz')
    ap.add_argument('--imgsz', type=int, default=320)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--frames', default='0', help='逗号分隔的帧号，all=全部 13 帧')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    model = YOLO(a.weights)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[det] weights={a.weights} device={dev}')

    tf = tarfile.open(a.tar, 'r')
    names = sorted(n for n in tf.getnames() if n.endswith('views.npz'))
    if a.limit:
        names = names[:a.limit]
    print(f'[det] {len(names)} 个样本')

    # 先聚成 (图, sid, frame, view) 的大列表，再按 batch 送进模型，避免逐张调用的开销
    sids, frames, views, polys, confs = [], [], [], [], []
    buf_img, buf_meta = [], []

    def flush():
        if not buf_img:
            return
        rs = model.predict(buf_img, imgsz=a.imgsz, batch=a.batch, conf=a.conf,
                           verbose=False, device=dev, retina_masks=True)
        for r, meta in zip(rs, buf_meta):
            sid, fr, vw = meta
            for c, cf in masks_to_polys(r, a.conf):
                sids.append(sid); frames.append(fr); views.append(vw)
                polys.append(c); confs.append(cf)
        buf_img.clear(); buf_meta.clear()

    for i, nm in enumerate(names):
        sid = nm.split('/')[0]
        f = tf.extractfile(nm)
        z = np.load(io.BytesIO(f.read()))
        img = z['img']                        # [T,5,320,320,3] uint8
        T = img.shape[0]
        fr_list = range(T) if a.frames == 'all' else [int(x) for x in a.frames.split(',')]
        for fr in fr_list:
            if fr >= T:
                continue
            for vw in range(img.shape[1]):
                buf_img.append(img[fr, vw].copy())
                buf_meta.append((sid, fr, vw))
        if len(buf_img) >= 320:
            flush()
        if (i + 1) % 25 == 0:
            print(f'  {i + 1}/{len(names)} 帧/视角已出 {len(polys)} 个实例', flush=True)
    flush()

    print(f'[det] 共 {len(polys)} 个检测实例，写 {a.out}')
    # 多边形长度不一，必须用 object 数组逐个填（numpy 2.x 下 np.array(list) 会报 inhomogeneous）
    poly_arr = np.empty(len(polys), dtype=object)
    for i, p in enumerate(polys):
        poly_arr[i] = p
    np.savez_compressed(
        a.out,
        sid=np.array(sids), frame=np.array(frames, np.int16),
        view=np.array(views, np.int16), conf=np.array(confs, np.float32),
        poly=poly_arr,
    )


if __name__ == '__main__':
    main()
