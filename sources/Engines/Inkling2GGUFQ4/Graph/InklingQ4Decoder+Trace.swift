import Foundation
import Metal

extension InklingQ4Decoder {
    /// Encodes one visit and, when `TINYTITAN_LAYER_TRACE` enabled the trace
    /// at init, emits one stderr line for it. Split out of `InklingQ4Decoder`'s
    /// visit loop to keep that file under the production line cap, mirroring
    /// Ornith's `RealForwardRunner+DecodeMoETrace.swift`. The gate is checked
    /// before any clock read or string is built, so a run with the variable
    /// unset pays one branch per visit.
    ///
    /// Field semantics, chosen conservatively — no encode, commit or wait is
    /// reordered to make a field available:
    /// - `pos` is the chunk's first position. Decode is one token per chunk,
    ///   so it is exact there; a prefill chunk encodes all of its tokens'
    ///   visits in one pass and they share the value.
    /// - `body_us` — host wall time inside `encodeVisit` only. The
    ///   loop-controller message mixes the visit loop encodes just before the
    ///   call are not counted.
    /// - `wait_us` — increase in the decoder's committed-buffer wait time
    ///   (`endSegment`) during the visit. With `eventRouting` on (the decode
    ///   default for streamed experts) the whole token is one command buffer
    ///   and the shared-event resolutions run in the routing handlers during
    ///   the chunk's final `endSegment`, so per-visit `wait_us` reads 0 there;
    ///   the chunk total stays in `segmentWaitSeconds`.
    /// - `io_us` — increase in the expert cache's critical-path read time
    ///   (`statistics.readSeconds`) during the visit. Same attribution limit
    ///   as `wait_us` under event routing; with mapped experts there is
    ///   nothing to load and it is always 0.
    /// - `gpu_us` — GPU time of command buffers that completed during the
    ///   visit. Under event routing nothing completes before the chunk's
    ///   final `endSegment`, so it reads 0 there too.
    func encodeVisitTraced(
        position: Int, visit: Int, visitCount: Int, layer: InklingQ4LayerWeights,
        cur: Int, blocks: inout [Int], messages: [Int?], _ e: MTLComputeCommandEncoder
    ) throws -> Int {
        let started = traceActive ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0
        let waitBase = traceActive ? segmentWaitSeconds : 0
        let ioBase = traceActive ? (expertCache?.statistics.readSeconds ?? 0) : 0
        let gpuBase = traceActive ? segmentGPUSeconds : 0
        let next = try encodeVisit(
            visit: visit, layer: layer, cur: cur, blocks: &blocks, messages: messages, e)
        if traceActive {
            emitVisitTrace(
                position: position, visit: visit, visitCount: visitCount,
                bodyUs: Int((clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started) / 1000),
                waitUs: Int((segmentWaitSeconds - waitBase) * 1_000_000),
                ioUs: Int(((expertCache?.statistics.readSeconds ?? 0) - ioBase) * 1_000_000),
                gpuUs: Int((segmentGPUSeconds - gpuBase) * 1_000_000))
        }
        return next
    }

    /// The per-visit trace line. stderr, not stdout: this target sits inside
    /// `TinyTitanLib`'s product closure, and stdout belongs to the program
    /// that embeds the library.
    func emitVisitTrace(
        position: Int, visit: Int, visitCount: Int, bodyUs: Int, waitUs: Int, ioUs: Int,
        gpuUs: Int
    ) {
        let trace: String =
            "TinyTitan visit pos=\(position) V=\(visit)/\(visitCount) "
            + "body_us=\(bodyUs) wait_us=\(waitUs) "
            + "io_us=\(ioUs) gpu_us=\(gpuUs)\n"
        FileHandle.standardError.write(Data(trace.utf8))
    }
}
