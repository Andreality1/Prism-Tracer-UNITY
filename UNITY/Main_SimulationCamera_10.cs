using UnityEngine;

[RequireComponent(typeof(Camera))]
public class Main_SimulationCamera_10 : MonoBehaviour
{
    [Header("Dependencies")]
    [SerializeField] private ComputeShader hybridShader;
    
    [Header("Sensor Configuration")]
    [SerializeField] private Vector3 sensorPosition = new Vector3(8.0f, 0.65f, 4.5f); 
    [SerializeField] private Vector3 sensorRotation = new Vector3(0.0f, 0.0f, 90.0f);  
    [SerializeField] private Vector2 sensorExtents = new Vector2(2.0f, 2.0f);         

    [Header("Pinhole Settings")]
    [Tooltip("Distance in front of the sensor plane along its normal vector")]
    [SerializeField] private float pinholeDistance = 1.0f;

    [Header("Prism Transformation")]
    [SerializeField] private Vector3 prismPosition = new Vector3(1.0f, -0.2f, 4.5f);
    [SerializeField] private Vector3 prismRotation = new Vector3(0.0f, 0.0f, 0.0f);
    [SerializeField] private Vector3 prismScale = new Vector3(1.0f, 1.0f, 1.0f);

    [Header("Light Source Settings")]
    [SerializeField] private Vector3 lightPosition = new Vector3(0.5f, 2.0f, 3.8f);
    [Tooltip("Crank this value up for extremely bright, blinding light (e.g., 150000.0)")]
    [SerializeField] private float lightIntensity = 150000.0f;

    private Camera _camera;
    private RenderTexture _targetBuffer;
    private RenderTexture _accumulationBuffer; 
    private RenderTexture _sensorBuffer; 

    private int _currentSample = 0; 
    private Matrix4x4 _previousCameraMatrix; 
    private Vector3 _previousSensorPos;
    private Vector3 _previousSensorRot;
    private Vector2 _previousSensorExtents;
    private float _previousPinholeDistance;

    private Vector3 _previousPrismPos;
    private Vector3 _previousPrismRot;
    private Vector3 _previousPrismScale;
    private Vector3 _previousLightPos;
    private float _previousLightIntensity;

    private static readonly int ShaderTimeID = Shader.PropertyToID("_Time");
    private static readonly int ShaderSampleIndexID = Shader.PropertyToID("_SampleIndex");

    private void Awake() => _camera = GetComponent<Camera>();
    private void Start() => _camera.depthTextureMode = DepthTextureMode.Depth;

    private void OnRenderImage(RenderTexture source, RenderTexture destination)
    {
        EnsureRenderBuffersCreated(source.width, source.height);
        if (hybridShader == null) { Graphics.Blit(source, destination); return; }

        Matrix4x4 currentCamMatrix = _camera.transform.localToWorldMatrix;
        
        bool sensorChanged = sensorPosition != _previousSensorPos || 
                             sensorRotation != _previousSensorRot || 
                             sensorExtents != _previousSensorExtents ||
                             pinholeDistance != _previousPinholeDistance;

        bool prismOrLightChanged = prismPosition != _previousPrismPos ||
                                   prismRotation != _previousPrismRot ||
                                   prismScale != _previousPrismScale ||
                                   lightPosition != _previousLightPos ||
                                   lightIntensity != _previousLightIntensity;

        if (currentCamMatrix != _previousCameraMatrix || sensorChanged || prismOrLightChanged)
        {
            _currentSample = 0;
            _previousCameraMatrix = currentCamMatrix;
            _previousSensorPos = sensorPosition;
            _previousSensorRot = sensorRotation;
            _previousSensorExtents = sensorExtents;
            _previousPinholeDistance = pinholeDistance;
            
            _previousPrismPos = prismPosition;
            _previousPrismRot = prismRotation;
            _previousPrismScale = prismScale;
            _previousLightPos = lightPosition;
            _previousLightIntensity = lightIntensity;
            
            ClearBuffer(_accumulationBuffer);
            ClearBuffer(_sensorBuffer);
        }
        _currentSample++; 

        int pinholeKernel = hybridShader.FindKernel("CS_RenderPinholeSensor");
        int mainKernel = hybridShader.FindKernel("CSMain");
        
        int threadGroupsX = Mathf.CeilToInt(source.width / 32.0f);
        int threadGroupsY = Mathf.CeilToInt(source.height / 32.0f);

        Matrix4x4 prismL2W = Matrix4x4.TRS(prismPosition, Quaternion.Euler(prismRotation), prismScale);
        Matrix4x4 prismW2L = prismL2W.inverse;

        // Pass 1 Uniforms
        hybridShader.SetTexture(pinholeKernel, "SensorBuffer", _sensorBuffer);
        hybridShader.SetMatrix("_SensorLocalToWorld", Matrix4x4.TRS(sensorPosition, Quaternion.Euler(sensorRotation), Vector3.one));
        hybridShader.SetMatrix("_SensorWorldToLocal", Matrix4x4.TRS(sensorPosition, Quaternion.Euler(sensorRotation), Vector3.one).inverse);
        hybridShader.SetVector("_SensorExtents", new Vector4(sensorExtents.x, sensorExtents.y, 0f, 0f));
        hybridShader.SetFloat("_PinholeDistance", pinholeDistance);
        hybridShader.SetFloat(ShaderTimeID, Time.time);
        hybridShader.SetInt(ShaderSampleIndexID, _currentSample);

        hybridShader.SetMatrix("_PrismWorldToLocal", prismW2L);
        hybridShader.SetMatrix("_PrismLocalToWorld", prismL2W);
        hybridShader.SetVector("_LightPosition", new Vector4(lightPosition.x, lightPosition.y, lightPosition.z, 1.0f));
        hybridShader.SetFloat("_LightIntensity", lightIntensity);

        // Dispatch Pass 1
        hybridShader.Dispatch(pinholeKernel, threadGroupsX, threadGroupsY, 1);

        // Pass 2 Uniforms
        hybridShader.SetTexture(mainKernel, "BackgroundSource", source);
        hybridShader.SetTexture(mainKernel, "_CameraDepthTexture", Shader.GetGlobalTexture("_CameraDepthTexture"));
        hybridShader.SetTexture(mainKernel, "Result", _targetBuffer);
        hybridShader.SetTexture(mainKernel, "AccumulationBuffer", _accumulationBuffer);
        hybridShader.SetTexture(mainKernel, "SensorBuffer", _sensorBuffer);

        hybridShader.SetMatrix("_CameraToWorld", _camera.cameraToWorldMatrix);
        hybridShader.SetMatrix("_CameraInverseProjection", _camera.projectionMatrix.inverse);
        hybridShader.SetVector("_ZBufferParams", Shader.GetGlobalVector("_ZBufferParams"));
        hybridShader.SetMatrix("_SensorLocalToWorld", Matrix4x4.TRS(sensorPosition, Quaternion.Euler(sensorRotation), Vector3.one));
        hybridShader.SetMatrix("_SensorWorldToLocal", Matrix4x4.TRS(sensorPosition, Quaternion.Euler(sensorRotation), Vector3.one).inverse);
        hybridShader.SetVector("_SensorExtents", new Vector4(sensorExtents.x, sensorExtents.y, 0f, 0f));
        hybridShader.SetFloat("_PinholeDistance", pinholeDistance);

        hybridShader.SetMatrix("_PrismWorldToLocal", prismW2L);
        hybridShader.SetMatrix("_PrismLocalToWorld", prismL2W);
        hybridShader.SetVector("_LightPosition", new Vector4(lightPosition.x, lightPosition.y, lightPosition.z, 1.0f));
        hybridShader.SetFloat("_LightIntensity", lightIntensity);

        // Dispatch Pass 2
        hybridShader.Dispatch(mainKernel, threadGroupsX, threadGroupsY, 1);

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

        if (_sensorBuffer == null || _sensorBuffer.width != width || _sensorBuffer.height != height)
        {
            if (_sensorBuffer != null) _sensorBuffer.Release();
            _sensorBuffer = new RenderTexture(width, height, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear)
            {
                enableRandomWrite = true,
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp
            };
            _sensorBuffer.Create();
            ClearBuffer(_sensorBuffer);
            _currentSample = 0;
        }
    }

    private void OnDisable()
    {
        if (_targetBuffer != null) _targetBuffer.Release();
        if (_accumulationBuffer != null) _accumulationBuffer.Release();
        if (_sensorBuffer != null) _sensorBuffer.Release();
    }
}