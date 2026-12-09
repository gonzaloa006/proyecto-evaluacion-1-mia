# Procedimientos de ERP, Red Local e Impresoras

## Bloqueo de Base de Datos o Caída del ERP en Cierre
1. Verificar bloqueos activos (locks) en la instancia principal del ERP.
2. No reiniciar el servidor de aplicaciones sin antes hacer volcado de sesiones activas.
3. Escalar de inmediato al administrador de bases de datos (DBA) de guardia si ocurre en horario de cierre contable o facturación.

## Error de permisos en módulos de consulta del ERP
1. Comprobar el grupo de Active Directory asignado al usuario (ROL_ERP_CONSULTA vs ROL_ERP_GESTOR).
2. Solicitar aprobación del responsable del departamento antes de ampliar permisos de escritura.

## Caída de red en planta u oficina
1. Verificar conectividad contra la puerta de enlace y estado de los switches de acceso de la planta afectada.
2. Si afecta a toda una planta o departamento, abrir incidencia de Prioridad Alta con el proveedor de telecomunicaciones.

## Error de cola de impresión
1. Reiniciar el servicio Spooler de Windows (net stop spooler && net start spooler).
2. Vaciar la carpeta C:\Windows\System32\spool\PRINTERS y volver a enviar el documento.
