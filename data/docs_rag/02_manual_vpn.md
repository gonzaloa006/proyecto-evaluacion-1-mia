# Manual de Resolución de Incidencias VPN Corporativa

## Error de conexión o caída total de VPN (Error 809 / Timeout)
1. Verificar si el usuario tiene conexión a Internet estable fuera de la VPN.
2. Comprobar el estado del concentrador VPN principal (vpn-eu1.empresa.local) y el secundario (vpn-eu2.empresa.local).
3. Si el concentrador principal está caído, indicar al usuario que seleccione el perfil de respaldo "VPN-Backup-EU2" en el cliente FortiClient/GlobalProtect.
4. Reiniciar el servicio de red local o renovar la IP mediante ipconfig /release e ipconfig /renew.
5. Si el fallo afecta a múltiples usuarios simultáneamente, escalar como incidencia de Prioridad Alta al equipo de Redes.

## Error de autenticación MFA en VPN
1. Confirmar que la hora del dispositivo móvil está sincronizada automáticamente (un desfase mayor a 30 segundos invalida los códigos TOTP).
2. Solicitar reinicio de token MFA desde el portal de autoservicio si el usuario cambió de teléfono.
