# Progreso del proyecto – Tema 15: Segmentación de clientes para marketing

Última actualización: 02-12-2026

## Contexto
- Ramo: Inteligencia Artificial 2026-2. Enunciado: `Enunciado proyecto Semestral IA 2026.pdf`.
- Grupo: Felipe Andrés Merino Gutiérrez, Gabriel Alonso Ganga Vásquez, Sadrach Roy Ortega Torres.
- Tema 15 (Área 3, ML): RFM + escalado, K-Means (codo + silueta) comparado con jerárquico o DBSCAN, PCA para visualizar, scikit-learn + Streamlit.
- Baseline exigido: segmentación RFM por cuantiles (reglas fijas).

## Fechas
| Fecha (subir hasta 23:59 del día anterior) | Entrega | Estado |
|---|---|---|
| 29-oct (28-oct) | Propuesta: PDF máx. 3 págs. con portada y tabla de integrantes | Entregada |
| 19-nov (18-nov) | Avance 1: flujo del sistema, EDA, código base, baseline con métrica, logs, borrador de interfaz, apoyo IAG. ZIP + PDF máx. 4 págs. + 4 láminas | Entregado |
| 26-nov (25-nov) | Avance 2: resultados vs baseline, interfaz, análisis crítico, anexo IAG parcial. Video 1-2 min + informe máx. 5 págs. + ZIP | Entregado |
| 3-dic (2-dic) | Final: informe máx. 10 págs., presentación 12+3 min, ZIP con README/requirements/dataset, código en GitHub | Informe, láminas, código e interfaz listos; falta subir a GitHub y ensayar |

Formato del informe: Arial 11, justificado, interlineado 1.5, espaciado 0; títulos Arial 12 o 14.

## Lo realizado
1. **Dataset**: Online Retail II (UCI, CC BY 4.0), 2 hojas unidas.
2. **`src/datos.py`**: descarga, limpieza, RFM y log1p. 1.067.371 filas → 779.425 tras limpieza; 5.878 clientes, 41 países.
3. **`src/exploracion.py`**: EDA (figuras y tablas en `resultados/`).
4. **`src/modelos.py`**: baseline RFM por cuantiles (6 segmentos) y K-Means preliminar, partición 70/30.

   | Modelo (test) | Grupos | Silueta | Davies-Bouldin | Calinski-Harabasz |
   |---|---|---|---|---|
   | Baseline RFM cuantiles | 6 | 0,201 | 1,285 | 886,0 |
   | K-Means k=4 | 4 | 0,363 | 0,907 | 1.507,8 |
   | K-Means k=6 | 6 | 0,337 | 0,952 | 1.399,5 |

5. **`src/configuraciones.py`**: comparación de configuraciones (con/sin log, StandardScaler vs RobustScaler, k=4 vs k=5) y estabilidad con 11 semillas (silueta desv. 0,0002; ARI mínimo 0,98).
6. **`src/wireframe.py`**: boceto de la interfaz.
7. **`src/run_all.py`**: ejecuta todas las etapas y guarda un log por etapa en `resultados/`.
8. **Diagrama de flujo** del sistema (entrada, proceso, salida), hecho por el equipo.
9. **Informe de avance 1** (PDF) y **presentación** de 4 láminas.

10. **`src/comparacion.py`** (Avance 2): convergencia de K-Means, jerárquico Ward (barrido de k y dendrograma), DBSCAN (gráfico k-distancia y barrido de eps / min_samples) y tabla comparativa en prueba.

   | Modelo (test) | Grupos | Silueta | Davies-Bouldin | Calinski-Harabasz | ARI vs K-Means |
   |---|---|---|---|---|---|
   | Baseline RFM cuantiles | 6 | 0,201 | 1,285 | 886,0 | 0,54 |
   | K-Means k=4 | 4 | 0,363 | 0,907 | 1.507,8 | 1,00 |
   | Jerárquico Ward k=4 | 4 | 0,360 | 0,899 | 1.463,3 | 0,74 |
   | DBSCAN eps=0,4, min_samples=6 | 2 (+3,1 % ruido) | 0,282 | 1,019 | 862,6 | 0,15 |

11. **`src/segmentos.py`** (Avance 2): nombres de segmentos (VIP, Recientes poco frecuentes, En riesgo, Perdidos), campaña por segmento, cruce con el baseline y modelo guardado en `modelos/segmentador.joblib`. Los VIP son el 20,6 % de los clientes y el 74,1 % de las ventas.
12. **`src/app.py`** (Avance 2): interfaz Streamlit con 5 pestañas (Datos, Clusters, Perfiles, Campañas, Comparación), conectada al modelo guardado. Capturas en la carpeta `Capturas interfaz`.

13. **Entrega final** (02-12-2026):
    - Partición 60/20/20 (entrenamiento/validación/prueba): k, eps, min_samples y la configuración se eligen con validación; la prueba solo se usa para el resultado final.
    - Variable extra probada (n° de productos distintos, configuración D): empeora la silueta en validación (0,313 frente a 0,371), así que no se usa.
    - Análisis de sesgo por país: silueta 0,370 en Reino Unido y 0,329 en el resto; fuera del Reino Unido hay más VIP y menos Perdidos.
    - Interfaz: filtros por periodo y país, ayudas en las métricas y aviso de uso académico.
    - Dataset limpio incluido (`transacciones_limpias.csv.gz`, 5,4 MB), README con resultados esperados y `.gitignore` para GitHub.

   | Modelo (prueba, 1.176 clientes) | Grupos | Silueta | Davies-Bouldin | Calinski-Harabasz |
   |---|---|---|---|---|
   | Baseline RFM cuantiles | 6 | 0,197 | 1,299 | 563,0 |
   | K-Means k=4 | 4 | 0,352 | 0,930 | 959,4 |
   | Jerárquico Ward k=4 | 4 | 0,341 | 0,951 | 944,8 |
   | DBSCAN eps=0,4, min_samples=6 | 2 (+4,0 % ruido) | 0,277 | 1,002 | 563,7 |

## Pendiente para el 3-dic
- [ ] Subir el código a GitHub y poner el link en el informe.
- [ ] Agregar las capturas de los prompts al Link Drive del Anexo IAG.
- [ ] Ensayar la presentación de 12 minutos con la demo en vivo y grabar el video de respaldo.
