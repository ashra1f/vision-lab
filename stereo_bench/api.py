"""Receive two concatenated gray8 planes. Return a little-endian float32 map."""
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from starlette.concurrency import run_in_threadpool
import numpy as np

from stereo import matcher, predict

app = FastAPI(title="Stereo Bench")


def compute(payload, width, height, method):
    frames = np.frombuffer(payload, dtype=np.uint8).reshape(2, height, width)
    return predict(matcher(method), *frames).astype("<f4").tobytes()


@app.post("/disparity")
async def disparity(request: Request, width: int = Query(ge=96, le=1920),
                    height: int = Query(ge=32, le=1080),
                    method: Literal["bm", "sgbm"] = "sgbm"):
    expected = width * height * 2
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > expected:
            raise HTTPException(413, "Too many bytes for specified dimensions")
        payload.extend(chunk)
    if len(payload) != expected:
        raise HTTPException(400, "Incomplete stereo pair")
    result = await run_in_threadpool(compute, payload, width, height, method)
    return Response(result, media_type="application/octet-stream")
