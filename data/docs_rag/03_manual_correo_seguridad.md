# Guía de Correo Corporativo y Protocolo de Seguridad (Phishing)

## Sospecha de Phishing o Enlace Malicioso Pulsado
Si un usuario reporta haber recibido un correo sospechoso o haber pulsado un enlace de phishing:
1. Clasificar siempre como Prioridad Alta por riesgo de compromiso de credenciales.
2. Aislar inmediatamente el equipo de la red corporativa (desconectar Wi-Fi/cable o aislar desde consola EDR).
3. Forzar el cierre de todas las sesiones activas en Microsoft 365 / Google Workspace y revocar tokens.
4. Restablecer la contraseña del usuario y regenerar el segundo factor de autenticación (MFA).
5. Bloquear el dominio remitente en la pasarela de correo y analizar el mensaje en el SOC.

## Lentitud o fallo de sincronización de correo
1. Comprobar el estado del servidor Exchange / servicio cloud.
2. Limpiar la caché local del cliente de correo (archivo OST) y reiniciar la aplicación.
3. Si solo ocurre en el dispositivo móvil, eliminar y volver a añadir la cuenta corporativa.
