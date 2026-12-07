"""Device-side address translation and NVFP4 record transfers for tiered QSA."""
import torch
import triton
import triton.language as tl


@triton.jit
def _physical_groups(indices, requests, pages, groups, indices_row, indices_col, req_stride,
                     pages_row, pages_col, width, PAGE: tl.constexpr, RATIO: tl.constexpr,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    first = tl.load(indices + row * indices_row + col * RATIO * indices_col, col < width, -1)
    req = tl.load(requests + row * req_stride)
    page = tl.load(pages + req * pages_row + first // PAGE * pages_col, first >= 0, 0)
    group = page * (PAGE // RATIO) + first % PAGE // RATIO
    tl.store(groups + row * width + col, tl.where(first >= 0, group, -1), col < width)


def physical_groups(indices, requests, pages, page_size, ratio):
    rows = indices.shape[0]
    width = triton.cdiv(indices.shape[1], ratio)
    groups = torch.empty((rows, width), dtype=torch.int32, device=indices.device)
    if rows and width:
        _physical_groups[(rows, triton.cdiv(width, 256))](
            indices, requests, pages, groups, *indices.stride(), requests.stride(0),
            *pages.stride(), width, page_size, ratio, 256,
        )
    return groups


@triton.jit
def _copy_records(k, v, ks, vs, slots, records, PACK: tl.constexpr,
                  CODES: tl.constexpr, SCALES: tl.constexpr, RECORD: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(slots + row).to(tl.int64)
    record = records + row * RECORD
    code = tl.arange(0, CODES)
    scale = tl.arange(0, SCALES)
    if PACK:
        payload: tl.constexpr = 2 * (CODES + SCALES)
        pad = payload + tl.arange(0, triton.next_power_of_2(RECORD - payload))
        tl.store(record + pad, 0, pad < RECORD)
        tl.store(record + code, tl.load(k + slot * CODES + code))
        tl.store(record + CODES + code, tl.load(v + slot * CODES + code))
        tl.store(record + 2 * CODES + scale, tl.load(ks + slot * SCALES + scale))
        tl.store(record + 2 * CODES + SCALES + scale, tl.load(vs + slot * SCALES + scale))
    else:
        tl.store(k + slot * CODES + code, tl.load(record + code))
        tl.store(v + slot * CODES + code, tl.load(record + CODES + code))
        tl.store(ks + slot * SCALES + scale, tl.load(record + 2 * CODES + scale))
        tl.store(vs + slot * SCALES + scale, tl.load(record + 2 * CODES + SCALES + scale))


def copy_records(views, slots, records, *, pack):
    # Tier creation restricts the geometry to 1024 code bytes and 128 scale bytes per K or V.
    _copy_records[(slots.numel(),)](*views, slots, records, pack, views[0].shape[1],
                                    views[2].shape[1], records.shape[1])
