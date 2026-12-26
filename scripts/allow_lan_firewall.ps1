$ErrorActionPreference = "Stop"
$rules = @(
    @{ Name = "Cigbutt Vision HTTPS 5443"; Port = "5443" },
    @{ Name = "Cigbutt Vision HTTP 5000"; Port = "5000" }
)

foreach ($item in $rules) {
    $existing = Get-NetFirewallRule -DisplayName $item.Name -ErrorAction SilentlyContinue
    if ($existing) {
        Write-Host ("Already exists: " + $item.Name)
    } else {
        New-NetFirewallRule -DisplayName $item.Name -Direction Inbound -Action Allow -Protocol TCP -LocalPort $item.Port -Profile Private | Out-Null
        Write-Host ("Added private-network rule: " + $item.Name)
    }
}

Write-Host ""
Write-Host "Done. Other computers on the same private LAN can now reach port 5443."
Read-Host "Press Enter to close"
