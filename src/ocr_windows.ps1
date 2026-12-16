# Run with Windows PowerShell 5.1. Uses only the installed English OCR engine.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
}
function Wait-OcrOperation($operation, [Type]$resultType) {
    $task = $asTask.MakeGenericMethod($resultType).Invoke($null, @($operation))
    $task.GetAwaiter().GetResult()
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('en-US'))
if (!$engine) { throw 'English OCR unavailable' }
$root = Split-Path $PSScriptRoot
$sample = Join-Path $root 'data/sample50'
$output = Join-Path $root 'outputs/ocr_windows_en_US'
$null = New-Item -ItemType Directory -Path $output -Force
$rows = Import-Csv (Join-Path $sample 'sample_manifest.csv') -Encoding UTF8
if ($rows.Count -ne 50) { throw 'Expected 50 files' }
$results = foreach ($row in $rows) {
    $stream = $bitmap = $null
    $message = $text = ''
    $timer = [Diagnostics.Stopwatch]::new()
    try {
        $path = Join-Path $sample $row.file
        $file = Wait-OcrOperation ([Windows.Storage.StorageFile]::GetFileFromPathAsync($path)) ([Windows.Storage.StorageFile])
        $stream = Wait-OcrOperation ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        $decoder = Wait-OcrOperation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Wait-OcrOperation ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $timer.Start()
        $result = Wait-OcrOperation ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $timer.Stop()
        $text = ($result.Lines | ForEach-Object { $_.Text }) -join "`n"
    } catch {
        $message = $_.Exception.Message
    } finally {
        if ($bitmap) { $bitmap.Dispose() }
        if ($stream) { $stream.Dispose() }
    }
    [pscustomobject]@{
        paper=$row.paper; file=$row.file; kind=$row.kind; engine='Windows.Media.Ocr'; language='en-US'
        status=$(if ($message) {'error'} elseif ($text.Trim()) {'ok'} else {'empty'})
        elapsed_ms=$timer.ElapsedMilliseconds; chars=$text.Length
        words=[regex]::Matches($text,'\S+').Count; text=$text; error=$message
    }
}
$results | Export-Csv (Join-Path $output 'results.csv') -NoTypeInformation -Encoding UTF8
$results | Group-Object status | Select-Object Name, Count
$results | Where-Object error | Select-Object -First 1 -ExpandProperty error
