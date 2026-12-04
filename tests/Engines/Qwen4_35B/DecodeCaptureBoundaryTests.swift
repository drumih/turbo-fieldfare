import Testing

@testable import Qwen4_35B

@Suite struct DecodeCaptureBoundaryTests {
    @Test func completedLayerLimitIncludesTheBoundaryLayer() {
        #expect(RealForwardRunner.shouldCaptureCompletedDecodeLayer(3, layerLimit: 3))
        #expect(!RealForwardRunner.shouldCaptureCompletedDecodeLayer(4, layerLimit: 3))
        #expect(!RealForwardRunner.shouldCaptureCompletedDecodeLayer(-1, layerLimit: 3))
    }

    @Test func finalDrainSelectsTheLastLayerOnlyWithinTheLimit() {
        #expect(RealForwardRunner.finalDecodeCaptureLayer(layerCount: 40, layerLimit: 39) == 39)
        #expect(RealForwardRunner.finalDecodeCaptureLayer(layerCount: 40, layerLimit: 3) == nil)
        #expect(RealForwardRunner.finalDecodeCaptureLayer(layerCount: 0, layerLimit: 3) == nil)
    }
}
