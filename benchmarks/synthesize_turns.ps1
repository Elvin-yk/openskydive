# Render only public instructions, without recording or playback.
[CmdletBinding()]
param(
    [string]$Python = "python",
    [string]$Output = ".openskydive\turn-voice",
    [switch]$WindowsApps,
    [switch]$Extended,
    [switch]$Interruptions,
    [switch]$AlternateVoice,
    [switch]$Mandarin
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    if ($Extended -and -not $WindowsApps) { throw "-Extended requires -WindowsApps" }
    if ($AlternateVoice -and -not $Interruptions) { throw "-AlternateVoice requires -Interruptions" }
    if ($Mandarin) {
        if ($WindowsApps -or $Interruptions) { throw "Choose one speech inventory." }
        if (-not $PSBoundParameters.ContainsKey("Output")) { $Output = ".openskydive\mandarin-voice" }
        $text = & $Python -B -c "import json; from benchmarks.mandarin_speech import inventory; print(json.dumps(inventory(), ensure_ascii=True))"
    } elseif ($Interruptions) {
        if ($WindowsApps) { throw "Choose one speech inventory." }
        if (-not $PSBoundParameters.ContainsKey("Output")) {
            $Output = if ($AlternateVoice) { ".openskydive\alternate-voice" } else { ".openskydive\interruption-voice" }
        }
        $text = & $Python -B -c "import json; from benchmarks.hud_onset import PHRASES; print(json.dumps(list(PHRASES.items()), ensure_ascii=True))"
    } elseif ($Extended) {
        if (-not $PSBoundParameters.ContainsKey("Output")) { $Output = ".openskydive\windows-voice-extended" }
        $text = & $Python -B -c "import json; from benchmarks.windows_apps.extended import EXTENDED; print(json.dumps([[c.id, c.prompt] for c in EXTENDED], ensure_ascii=True))"
    } elseif ($WindowsApps) {
        if (-not $PSBoundParameters.ContainsKey("Output")) { $Output = ".openskydive\windows-voice" }
        $text = & $Python -B -c "import json; from benchmarks.windows_apps import CASES; print(json.dumps([[c.id, c.prompt] for c in CASES], ensure_ascii=True))"
    } else {
        $text = & $Python -B -c "import json; from benchmarks.turn_smoke import CASES, VARIANTS; print(json.dumps([[format(i, '02'), c[0]] for i, c in enumerate(CASES + VARIANTS, 1)], ensure_ascii=True))"
    }
    if ($LASTEXITCODE -ne 0) { throw "Could not read the public instructions." }
    $cases = $text | ConvertFrom-Json
    Add-Type -AssemblyName System.Speech
    $synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
    try {
        $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000, "Sixteen", "Mono")
        $root = (New-Item -ItemType Directory -Force -Path $Output).FullName
        $position = 0
        foreach ($case in $cases) {
            $wav = Join-Path $root ($case[0] + ".wav")
            if (Test-Path -LiteralPath $wav) { throw "File exists. Choose a fresh output directory." }
            $speaker = if ($case[1] -match "[\u4e00-\u9fff]") { "Huihui" } else { "Zira" }
            if ($AlternateVoice -and $speaker -eq "Zira") { $speaker = "Hazel" }
            $synth.SelectVoice("Microsoft $speaker Desktop")
            if ($AlternateVoice) {
                $synth.Rate = if ($position % 2) { 2 } else { -2 }
                $position++
            }
            if ($Mandarin) { $synth.Rate = $case[2] }
            $synth.SetOutputToWaveFile($wav, $format)
            $synth.Speak($case[1])
            $synth.SetOutputToNull()
        }
        Write-Output "Created $($cases.Count) synthetic instructions in $root."
    } finally {
        $synth.Dispose()
    }
} finally {
    Pop-Location
}
