$source = "$env:USERPROFILE\Desktop\lead-dl.zip"
$outputDir = "$env:USERPROFILE\Desktop\lead-dl"
$chunkSize = 1000000000L

if (!(Test-Path $source)) {
    Write-Host "ERROR: ZIP file not found!"
    exit
}

$inputFile = [System.IO.File]::OpenRead($source)
$buffer = New-Object byte[] (8MB)
$part = 1

try {
    while ($inputFile.Position -lt $inputFile.Length) {

        $partName = "lead-dl.zip.part{0:D3}" -f $part
        $partPath = Join-Path $outputDir $partName

        $outputFile = [System.IO.File]::Create($partPath)

        try {
            $remaining = [Math]::Min(
                $chunkSize,
                $inputFile.Length - $inputFile.Position
            )

            while ($remaining -gt 0) {
                $count = [int][Math]::Min(
                    $buffer.Length,
                    $remaining
                )

                $read = $inputFile.Read($buffer, 0, $count)

                if ($read -eq 0) { break }

                $outputFile.Write($buffer, 0, $read)
                $remaining -= $read
            }
        }
        finally {
            $outputFile.Dispose()
        }

        Write-Host "Created $partName"
        $part++
    }
}
finally {
    $inputFile.Dispose()
}

Write-Host "ZIP splitting completed!"