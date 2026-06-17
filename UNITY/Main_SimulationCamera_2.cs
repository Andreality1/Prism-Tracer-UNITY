using UnityEngine;

[RequireComponent(typeof(Camera))]
public class Main_SimulationCamera_2 : MonoBehaviour
{
    [Header("Dependencies")]
    [SerializeField] private ComputeShader hybridShader;
    
    [Header("Sensor Configuration")]
    [SerializeField] private Vector3 sensorPosition = new Vector3(8.0f, 0.65f, 4.5f); // Just above floor level
    [SerializeField] private Vector3 sensorRotation = new Vector3(0.0f, 0.0f, 90.0f);  // Faced flat up to capture rays
    [SerializeField] private Vector2 sensorExtents = new Vector2(2.0f, 2.0f);         // Bounds footprint vector



    private Camera _camera;
    private RenderTexture _targetBuffer;
    private RenderTexture _accumulationBuffer; 
    private RenderTexture _sensorBuffer; 

    private int _currentSample = 0; 
    private Matrix4x4 _previousCameraMatrix; 
    private Vector3 _previousSensorPos;
    private Vector3 _previousSensorRot;
    private Vector2 _previousSensorExtents;

    private static readonly int ShaderTimeID = Shader.PropertyToID("_Time");
    private static readonly int ShaderSampleIndexID = Shader.PropertyToID("_SampleIndex");

    private void Awake() => _camera = GetComponent<Camera>();
    private void Start() => _camera.depthTextureMode = DepthTextureMode.Depth;

    private void OnRenderImage(RenderTexture source, RenderTexture destination)
    {
        EnsureRenderBuffersCreated(source.width, source.height);
        if (hybridShader == null) { Graphics.Blit(source, destination); return; }

        // Detect transformation changes on either the Camera or the Sensor Plane to clear history buffers
        Matrix4x4 currentCamMatrix = _camera.transform.localToWorldMatrix;
        bool sensorChanged = sensorPosition != _previousSensorPos || 
                             sensorRotation != _previousSensorRot || 
                             sensorExtents != _previousSensorExtents;

        if (currentCamMatrix != _previousCameraMatrix || sensorChanged)
        {
            _currentSample = 0;
            _previousCameraMatrix = currentCamMatrix;
            _previousSensorPos = sensorPosition;
            _previousSensorRot = sensorRotation;
            _previousSensorExtents = sensorExtents;
            
            // Clear both accumulation maps to prevent temporal noise smearing artifacts
            ClearBuffer(_accumulationBuffer);
            ClearBuffer(_sensorBuffer);
        }
        _currentSample++; 

        int kernelIndex = hybridShader.FindKernel("CSMain");
        
        // Bind Buffers
        hybridShader.SetTexture(kernelIndex, "BackgroundSource", source);
        hybridShader.SetTexture(kernelIndex, "_CameraDepthTexture", Shader.GetGlobalTexture("_CameraDepthTexture"));
        hybridShader.SetTexture(kernelIndex, "Result", _targetBuffer);
        hybridShader.SetTexture(kernelIndex, "AccumulationBuffer", _accumulationBuffer);
        hybridShader.SetTexture(kernelIndex, "SensorBuffer", _sensorBuffer);

        // Bind Camera Uniforms
        hybridShader.SetMatrix("_CameraToWorld", _camera.cameraToWorldMatrix);
        hybridShader.SetMatrix("_CameraInverseProjection", _camera.projectionMatrix.inverse);
        hybridShader.SetVector("_ZBufferParams", Shader.GetGlobalVector("_ZBufferParams"));
        hybridShader.SetFloat(ShaderTimeID, Time.time);
        hybridShader.SetInt(ShaderSampleIndexID, _currentSample); 

        // --- SENSOR MATRIX COMPUTATION ---
        // Construct standard TRS transformation matrices for the bounded plane surface
        Matrix4x4 sensorTRS = Matrix4x4.TRS(sensorPosition, Quaternion.Euler(sensorRotation), Vector3.one);
        hybridShader.SetMatrix("_SensorLocalToWorld", sensorTRS);
        hybridShader.SetMatrix("_SensorWorldToLocal", sensorTRS.inverse);
        hybridShader.SetVector("_SensorExtents", new Vector4(sensorExtents.x, sensorExtents.y, 0f, 0f));

        // Dispatch Thread Grid Groups
        hybridShader.Dispatch(kernelIndex, Mathf.CeilToInt(source.width / 32.0f), Mathf.CeilToInt(source.height / 32.0f), 1);

        Graphics.Blit(_targetBuffer, destination);
    }

    private void ClearBuffer(RenderTexture buffer)
    {
        if (buffer == null) return;
        RenderTexture activeBackup = RenderTexture.active;
        RenderTexture.active = buffer;
        GL.Clear(true, true, Color.clear);
        RenderTexture.active = activeBackup;
    }

    private void EnsureRenderBuffersCreated(int width, int height)
    {
        if (_targetBuffer == null || _targetBuffer.width != width || _targetBuffer.height != height)
        {
            if (_targetBuffer != null) _targetBuffer.Release();
            _targetBuffer = new RenderTexture(width, height, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear) { enableRandomWrite = true };
            _targetBuffer.Create();
        }

        if (_accumulationBuffer == null || _accumulationBuffer.width != width || _accumulationBuffer.height != height)
        {
            if (_accumulationBuffer != null) _accumulationBuffer.Release();
            _accumulationBuffer = new RenderTexture(width, height, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear) { enableRandomWrite = true };
            _accumulationBuffer.Create();
            _currentSample = 0;
        }

        if (_sensorBuffer == null)
        {
            _sensorBuffer = new RenderTexture(512, 512, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear)
            {
                enableRandomWrite = true,
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp
            };
            _sensorBuffer.Create();
            ClearBuffer(_sensorBuffer);
        }
    }

    private void OnDisable()
    {
        if (_targetBuffer != null) _targetBuffer.Release();
        if (_accumulationBuffer != null) _accumulationBuffer.Release();
        if (_sensorBuffer != null) _sensorBuffer.Release();
    }
}