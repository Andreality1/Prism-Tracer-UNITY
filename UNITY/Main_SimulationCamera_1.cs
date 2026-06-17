using UnityEngine;

[RequireComponent(typeof(Camera))]
public class Main_SimulationCamera_1 : MonoBehaviour
{
    [SerializeField] private ComputeShader hybridShader;
    private Camera _camera;
    private RenderTexture _targetBuffer;
    private RenderTexture _accumulationBuffer; 
    
    // NEW: Persistent tracking buffer for the independent simulation sensor plane
    private RenderTexture _sensorBuffer; 

    private int _currentSample = 0; 
    private Matrix4x4 _previousCameraMatrix; 

    private static readonly int ShaderTimeID = Shader.PropertyToID("_Time");
    private static readonly int ShaderSampleIndexID = Shader.PropertyToID("_SampleIndex");

    private void Awake() => _camera = GetComponent<Camera>();

    private void Start() => _camera.depthTextureMode = DepthTextureMode.Depth;

    private void OnRenderImage(RenderTexture source, RenderTexture destination)
    {
        // Dynamically match the buffer sizes to your screen view resolution and setup the sensor
        EnsureRenderBuffersCreated(source.width, source.height);
        if (hybridShader == null) { Graphics.Blit(source, destination); return; }

        // If the camera moves or rotates, drop accumulation sample down to 0 to clear noise smearing
        Matrix4x4 currentMatrix = _camera.transform.localToWorldMatrix;
        if (currentMatrix != _previousCameraMatrix)
        {
            _currentSample = 0;
            _previousCameraMatrix = currentMatrix;
            
            // Clear the decoupled physical sensor buffer when camera transforms shift
            RenderTexture activeBackup = RenderTexture.active;
            RenderTexture.active = _sensorBuffer;
            GL.Clear(true, true, Color.clear);
            RenderTexture.active = activeBackup;
        }
        _currentSample++; 

        int kernelIndex = hybridShader.FindKernel("CSMain");
        
        // Bind required native frame rendering references
        hybridShader.SetTexture(kernelIndex, "BackgroundSource", source);
        hybridShader.SetTexture(kernelIndex, "_CameraDepthTexture", Shader.GetGlobalTexture("_CameraDepthTexture"));
        hybridShader.SetTexture(kernelIndex, "Result", _targetBuffer);
        hybridShader.SetTexture(kernelIndex, "AccumulationBuffer", _accumulationBuffer);
        
        // NEW: Bind our simulation sensor plane output target buffer
        hybridShader.SetTexture(kernelIndex, "SensorBuffer", _sensorBuffer);

        // Compute Inverse Matrices for spatial ray tracing conversions
        Matrix4x4 cameraToWorld = _camera.cameraToWorldMatrix;
        Matrix4x4 inverseProjection = _camera.projectionMatrix.inverse;

        hybridShader.SetMatrix("_CameraToWorld", cameraToWorld);
        hybridShader.SetMatrix("_CameraInverseProjection", inverseProjection);
        hybridShader.SetVector("_ZBufferParams", Shader.GetGlobalVector("_ZBufferParams"));
        
        hybridShader.SetFloat(ShaderTimeID, Time.time);
        hybridShader.SetInt(ShaderSampleIndexID, _currentSample); 

        // Dispatch precisely sized grid threads 
        hybridShader.Dispatch(kernelIndex, Mathf.CeilToInt(source.width / 32.0f), Mathf.CeilToInt(source.height / 32.0f), 1);

        // Present the final combined buffer
        Graphics.Blit(_targetBuffer, destination);
    }

    private void EnsureRenderBuffersCreated(int width, int height)
    {
        if (_targetBuffer == null || _targetBuffer.width != width || _targetBuffer.height != height)
        {
            if (_targetBuffer != null) _targetBuffer.Release();
            _targetBuffer = new RenderTexture(width, height, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear)
            //a
            {
                enableRandomWrite = true
            };
            _targetBuffer.Create();
        }

        if (_accumulationBuffer == null || _accumulationBuffer.width != width || _accumulationBuffer.height != height)
        {
            if (_accumulationBuffer != null) _accumulationBuffer.Release();
            _accumulationBuffer = new RenderTexture(width, height, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear)
            {
                enableRandomWrite = true
            };
            _accumulationBuffer.Create();
            _currentSample = 0;
        }

        // NEW: Initialize persistent simulation sensor texture map if it doesn't exist
        if (_sensorBuffer == null)
        {
            // 512x512 resolution chosen for granular sampling grid precision; can be scaled up as needed
            _sensorBuffer = new RenderTexture(512, 512, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear)
            {
                enableRandomWrite = true,
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp
            };
            _sensorBuffer.Create();
            
            // Initial clear operation to zero out data memory state
            RenderTexture activeBackup = RenderTexture.active;
            RenderTexture.active = _sensorBuffer;
            GL.Clear(true, true, Color.clear);
            RenderTexture.active = activeBackup;
        }
    }

    private void OnDisable()
    {
        if (_targetBuffer != null) _targetBuffer.Release();
        if (_accumulationBuffer != null) _accumulationBuffer.Release();
        if (_sensorBuffer != null) _sensorBuffer.Release(); // NEW: Explicitly dump unmanaged device resource memory
    }
}