# Revisión crítica de la metodología del technical report DeMemteAttractor E5

## Resumen ejecutivo

El technical report proporcionado recapitula la variante **E5** del notebook `e5_final_clean.ipynb`, centrada en clasificación robusta de **Flowers102** mediante una **ResNet18 congelada**, una **memoria latente vector-cuantizada**, un **atractor residual**, y una **compuerta de intervención** guiada por incertidumbre, familiaridad, conflicto y riesgo OOD, entrenada en **tres fases** y evaluada con un criterio compuesto de robustez y seguridad de intervención. El propio reporte enfatiza que el éxito no se define por precisión aislada, sino por una combinación de precisión limpia, desempeño corrupto, orden funcional del gate, y bajas tasas de cambios dañinos y “pareidolia”. fileciteturn6file0

La revisión de literatura sugiere que la **intuición general del diseño** es metodológicamente seria: el uso de un backbone preentrenado en un régimen de pocos datos, el interés por estimar incertidumbre bajo shift, la evaluación bajo corrupciones comunes y el mecanismo de abstención/intervención selectiva están bien respaldados por literatura sólida en visión por computador y aprendizaje confiable. ResNet sigue siendo una arquitectura fundacional; el transfer learning es un estándar fuerte en visión; la clasificación selectiva, la calibración y la detección OOD constituyen líneas maduras; y los benchmarks de common corruptions se han consolidado como práctica aceptada para robustez. citeturn36search1turn19search0turn39search0turn38search0turn13search9

Sin embargo, **las debilidades metodológicas más importantes no están en la idea arquitectónica, sino en la validación empírica**. El reporte se apoya en un único conjunto de resultados cargados desde artefactos, sin intervalos de confianza, sin corridas múltiples por semilla, sin pruebas estadísticas, sin evaluación externa bajo shifts naturales, y con umbrales de aceptación muy específicos cuyo origen no queda documentado en el informe. Eso reduce la fuerza inferencial de la conclusión “E5 es la variante final ganadora”, porque hoy solo puede sostenerse con seguridad como una conclusión **interna al protocolo implementado**, no como una demostración robusta de superioridad general. fileciteturn6file0 citeturn14search1turn14search7turn34search0turn34search7turn38search0

Mi conclusión global es la siguiente: **mantendría la idea central del sistema**, pero **reescribiría el capítulo metodológico** del technical report para reforzar seis puntos de alta prioridad: comparabilidad del split de datos, ablationes del backbone y del gate, validación estadística con múltiples semillas, métricas estándar de calibración/OOD, evaluación bajo shifts más realistas, y documentación ética/técnica del dataset y del modelo. Esa combinación incrementaría tanto la credibilidad científica como la utilidad del reporte para terceros. citeturn19search0turn31search1turn32search1turn14search1turn17search2turn16search1

## Alcance, vacíos del report y decisiones metodológicas identificadas

El documento entregado no está “sin especificar”: sí describe con suficiente claridad la arquitectura base, el esquema de entrenamiento, la elección del dataset, la suite de corrupciones, el criterio de aceptación y varios resultados clave. En particular, identifica un backbone **ResNet18 preentrenado y congelado**, un proyector a 128 canales, un **cuantizador vectorial 2D con 1024 embeddings**, un **atractor residual MLP**, una **compuerta escalar** con prior interpretable, un entrenamiento en **tres fases**, y un protocolo experimental sobre **Flowers102** con redivisión estratificada de `train` y `val`, manteniendo el `test` oficial. fileciteturn6file0

A la vez, el report deja vacíos relevantes para una evaluación metodológica completa. No se hacen explícitos, al menos en el texto entregado, el **número de épocas**, **batch size**, **optimizador exacto**, **criterio de selección de checkpoints**, **origen exacto de los umbrales de aceptación**, ni el **número de corridas independientes** usadas para sostener los resultados reportados. Tampoco se documentan métricas de **uso del codebook** ni una auditoría formal de calibración. Estos vacíos obligan a que algunas recomendaciones sean prudentes y se centren en fortalecer la evidencia, no en invalidar de plano el sistema. fileciteturn6file0

Las decisiones metodológicas clave que emergen del report son ocho:

| Decisión metodológica | Opción actual del report | Dimensión principal |
|---|---|---|
| Backbone y diseño base | ResNet18 preentrenada en ImageNet y congelada | diseño, instrumentos |
| Memoria latente | proyector 1×1 + VQ 2D con 1024 embeddings + desproyector | diseño, validación interna |
| Mecanismo de corrección | atractor residual token a token | diseño |
| Control de intervención | gate con incertidumbre, familiaridad, conflicto y riesgo OOD | control de sesgos, validación |
| Esquema de entrenamiento | tres fases con SigReg y pérdida anti-pareidolia | recolección/optimización, sesgo |
| Muestreo y tamaño de muestra | Flowers102; concatena `train`+`val` y redivide estratificadamente | muestreo, tamaño muestral |
| Robustez y evaluación | corruptions sintéticas + criterio compuesto de aceptación | análisis estadístico/validación |
| Reproducibilidad, sesgo y ética | semilla fija, carga de artefactos, sin datasheet/model card | validación, sesgo, ética |

El flujo metodológico del report puede resumirse así:

```mermaid
flowchart LR
    A[Flowers102] --> B[ResNet18 preentrenada y congelada]
    B --> C[Proyector 1×1 a 128 canales]
    C --> D[Cuantización vectorial 2D]
    C --> E[Atractor residual]
    B --> F[Cabeza auxiliar]
    D --> G[Familiaridad y conflicto]
    F --> H[Incertidumbre]
    G --> I[Gate con prior interpretable]
    H --> I
    I --> J[Latente final modulada]
    J --> K[Clasificador final]
    K --> L[Evaluación limpia + corrupta]
```

Ese flujo es coherente con el texto del report y con el objetivo declarado de “usar memoria cuando ayuda y limitarla cuando puede causar errores inducidos”. fileciteturn6file0

## Arquitectura y modelado

### Backbone preentrenado y congelado

La decisión de usar una **ResNet18 preentrenada** es metodológicamente razonable. ResNet introdujo un marco residual que mejoró de manera decisiva la optimización de redes profundas y se convirtió en un baseline extremadamente estable para clasificación visual. Además, la literatura de transfer learning en visión muestra que los modelos con mejor pretraining en ImageNet suelen transferir bien a múltiples tareas. citeturn36search1turn36search0turn19search17

El punto débil no es la elección de ResNet18 en sí, sino haberla mantenido **congelada** durante todo el flujo principal. Kornblith y colegas encontraron que el transfer learning funciona bien en general, pero también observaron que, en **dos datasets pequeños de grano fino**, el pretraining en ImageNet aportó beneficios mínimos, lo que sugiere que las features fijas pueden no ser suficientemente especializadas para tareas finas como clasificación de flores. En la misma dirección, Ge y Yu mostraron que en tareas con pocos datos —incluyendo **Oxford Flowers 102**— el **selective joint fine-tuning** puede mejorar el rendimiento entre 2% y 10%, y SpotTune mostró que una política adaptativa de congelar o afinar capas puede superar estrategias globales rígidas. citeturn19search0turn31search1turn32search1

La evidencia, por tanto, apoya una formulación más cuidadosa: **el backbone congelado es una línea base defendible**, especialmente si se desea estabilidad y menor costo computacional, pero **no debería presentarse como la mejor opción metodológica sin ablationes** frente a un fine-tuning parcial o adaptativo. El report mejoraría mucho si comparara explícitamente: i) backbone totalmente congelado, ii) descongelado parcial en fase 3, iii) fine-tuning adaptativo. citeturn19search0turn31search1turn32search1turn21search10

### Memoria vector-cuantizada y atractor residual

La literatura ofrece una base teórica interesante para la parte más original del sistema. **VQ-VAE** legitimó el uso de representaciones discretas aprendidas mediante cuantización vectorial, mientras que la literatura sobre memorias atractoras y redes de Hopfield modernas refuerza la idea de **recuperar o completar patrones** desde señales incompletas o corruptas. Además, los denoising autoencoders mostraron desde temprano que aprender a reconstruir entradas limpias desde versiones perturbadas puede mejorar la robustez de la representación. citeturn23search0turn22search19turn22search9turn10search4

Eso apoya **la dirección conceptual** del report: usar una memoria latente cuantizada como ancla de familiaridad y un atractor residual como mecanismo de corrección es una extensión razonable de ideas existentes. El hecho de que el report use el error VQ normalizado como señal de familiaridad encaja con la intuición de que una representación lejana del codebook puede corresponder a regiones menos confiables del espacio latente. fileciteturn6file0 citeturn10search4turn23search0

La crítica importante es que la literatura también documenta problemas serios de **colapso del codebook** y **representation collapse** en cuantización vectorial. Estudios recientes señalan que una fracción grande de los códigos puede quedar infrautilizada y que este fenómeno degrada la capacidad discriminativa del espacio latente. Existen además alternativas como **residual quantization** para mejorar la capacidad representacional y distribuir mejor la cuantización. citeturn40search0turn40search9turn10search4

Por eso, aunque la decisión es defendible, el technical report está incompleto al no reportar indicadores como **perplexity del codebook**, **ratio de códigos activos**, **histogramas de uso**, ni sensibilidad a la cardinalidad del codebook. Sin esos datos, es difícil saber si la ganancia observada viene de una memoria bien utilizada o de un mecanismo parcialmente colapsado que aun así funciona en este benchmark. Mi recomendación es mantener la idea, pero **obligar una subsección de ablationes del VQ**: con y sin cuantización, con distinto tamaño de codebook, y con una variante de cuantización residual si el presupuesto lo permite. citeturn40search0turn40search9turn10search4

### Gate de incertidumbre, familiaridad y OOD

Este es, metodológicamente, uno de los componentes mejor alineados con la literatura contemporánea. La clasificación selectiva con reject option tiene un respaldo claro: Geifman y El-Yaniv mostraron que una red profunda puede operar con **riesgo objetivo** a costa de rechazar partes del espacio de entrada. La idea general de “intervenir menos donde el modelo no debe confiar” es también consistente con la literatura de incertidumbre y OOD. citeturn39search0turn38search0turn37search2

El report da un paso adicional razonable al no usar solo un gate aprendido opaco, sino un **prior interpretable** basado en incertidumbre, familiaridad y riesgo OOD. Ese híbrido entre restricciones mecanísticas y aprendizaje es, en principio, una buena decisión de diseño para sistemas donde importarían las fallas de intervención. También es coherente con resultados que muestran que la confianza softmax sin más es insuficiente bajo shift, y que hacen falta mecanismos adicionales para estimar incertidumbre útil. fileciteturn6file0 citeturn38search0turn33search1turn39search2

La crítica principal es doble. Primero, **la entropía de logits auxiliares** no garantiza buena calibración bajo shift; Ovadia et al. mostraron que muchos métodos de incertidumbre, especialmente los post-hoc más simples, se degradan con dataset shift. Segundo, la parte de “familiaridad” basada en error de reconstrucción/cuanti-zación se parece a familias de métodos donde la literatura ya ha señalado fragilidad: tanto la revisión crítica de autoencoders para OOD como trabajos específicos sobre reconstrucción señalan que el supuesto “OOD ↔ alto error de reconstrucción” puede fallar. citeturn38search0turn27search6turn27search2

Aquí la recomendación no es desmontar el gate, sino **calibrarlo mejor y compararlo con alternativas fuertes**. Las dos alternativas de mayor valor práctico son: **deep ensembles** para incertidumbre predictiva, y un score **Mahalanobis** o análogo de distancia en el espacio de features para OOD/near-OOD. Para llevarlo al máximo rigor, el gate final debería reportarse junto con una variante de **conformal prediction**, que añade garantías distribucionales sobre cobertura si se calibra correctamente. citeturn33search1turn39search2turn28search1

### Tabla comparativa de arquitectura y modelado

| Decisión | Opción actual del report | Evidencia a favor | Evidencia en contra o limitaciones | Alternativa recomendada | Prioridad |
|---|---|---|---|---|---|
| Backbone | ResNet18 ImageNet congelada | ResNet es baseline robusto; el transfer learning visual funciona bien en general. citeturn36search1turn19search17 | En datasets pequeños y de grano fino, las features fijas pueden transferir peor; Flowers102 ha mostrado mejoras con fine-tuning selectivo. citeturn19search0turn31search1turn32search1 | Comparar congelado vs descongelado parcial vs SpotTune o fine-tuning selectivo | Alta |
| Memoria latente | VQ 2D con 1024 embeddings | VQ-VAE y memorias asociativas respaldan representaciones discretas y pattern completion. citeturn10search4turn23search0turn22search19 | Riesgo de codebook collapse y pérdida de discriminabilidad; el report no muestra métricas de uso del codebook. citeturn40search0turn40search9 | Añadir perplexity/active codes; comparar con RQ-VAE o sin VQ | Alta |
| Atractor residual | Corrección token a token 128→512→128 | La corrección residual preserva la ruta directa y se alinea con denoising/pattern completion. citeturn22search19turn23search0 | El soporte directo para clasificación robusta segura es más indirecto que concluyente. citeturn22search9turn23search0 | Ablación “atractor on/off” y comparación con denoiser más simple | Media |
| Gate interpretado | Prior × MLP con incertidumbre, familiaridad y OOD | Selective classification y UQ bajo shift apoyan intervención selectiva. citeturn39search0turn38search0turn33search1 | Entropía y reconstrucción pueden ser poco fiables como señales OOD/calibración. citeturn38search0turn27search6turn27search2 | Ensembles + Mahalanobis + calibración conformal en validación | Alta |

## Datos, entrenamiento y robustez

### Dataset, muestreo y tamaño de muestra

Flowers102 es un dataset legítimo para una prueba de concepto de clasificación fina: la documentación oficial describe **102 clases**, con **40 a 258 imágenes por clase**, un total de **8,189 imágenes**, y variaciones de escala, pose e iluminación, además de categorías muy similares entre sí. Esto hace que el problema sea genuinamente fino y relativamente pequeño para entrenar arquitecturas novedosas desde cero. citeturn35search1turn21search3turn35search8

El report concatena los splits `train` y `val` del dataset en `torchvision`, y luego hace un **StratifiedShuffleSplit** con `val_ratio=0.2`, manteniendo el `test` oficial para evaluación final. Operativamente, esa decisión maximiza datos de entrenamiento y mantiene un test separado, lo cual es defendible cuando se exploran variantes complejas con pocos datos. fileciteturn6file0

El problema metodológico es otro: esa redivisión **rompe la comparabilidad directa** con trabajos que usan la partición oficial y agrega sensibilidad al split. En un dataset fino y pequeño, la varianza inducida por el particionado puede ser importante; y si, además, se usan umbrales de aceptación muy específicos en la fase de selección de variantes, el riesgo de “optimizar hacia ese split” crece. La literatura sobre benchmarking en ML insiste precisamente en que la varianza por data sampling, inicialización e hiperparámetros debe contabilizarse si se quiere inferir superioridad. citeturn14search1turn14search7

La mejor práctica aquí sería doble: **usar el split oficial como resultado principal comparable**, y emplear redivisiones repetidas o validación cruzada solo para selección/ablaciones internas. Después, si se desea, puede reportarse un modelo reentrenado sobre `train+val` como experimento suplementario, pero claramente separado del benchmark comparable. citeturn35search1turn21search3turn14search1

### Entrenamiento en tres fases y SigReg

El entrenamiento por fases es una decisión metodológicamente plausible. La literatura sobre **curriculum learning** sostiene que introducir la complejidad gradualmente puede mejorar convergencia y generalización, y las revisiones posteriores muestran que esa lógica se ha extendido a múltiples tareas, incluyendo problemas donde la robustez bajo shift importa. citeturn41search14turn41search20turn41search1

Bajo esa luz, la secuencia del report —primero estabilizar memoria, luego entrenar gate/atractor/cabezas, y al final ajustar conjuntamente con pérdida anti-pareidolia— tiene una racionalidad clara: primero se evita que la memoria aprenda bajo presión clasificatoria; luego se aprende el mecanismo de intervención; por último se ajusta el sistema completo. Además, la idea de regularizar la covarianza latente hacia una distribución más isotrópica tiene respaldo en trabajos recientes de **variance-covariance regularization**, que la asocian con representaciones más transferibles y menos colapsadas. fileciteturn6file0 citeturn24search1turn25search0turn25search1

La limitación es que el soporte más específico para **SIGReg** en aprendizaje supervisado de visión, sobre todo en pequeños datasets, aún es **emergente**. Buena parte de la evidencia reciente viene de preprints o de contextos auto-supervisados. Eso no invalida la decisión, pero sí obliga a presentarla como una **hipótesis metodológica prometedora**, no como una práctica ya consolidada. En otras palabras: el report hoy trata algunos componentes muy recientes como si su justificación empírica ya estuviera cerrada, y no lo está. citeturn25search0turn25search1turn24search1

Mi recomendación es simple: mantener la estructura en tres fases, pero exigir una **tabla de ablationes del cronograma** y otra de **regularizadores latentes**. El mínimo aceptable sería comparar: i) una fase, ii) dos fases, iii) tres fases; y, aparte, `Sin regularización` vs `VCReg/SigReg`. Sin eso, no se puede saber si la complejidad añadida es necesaria o solo conveniente en esta corrida concreta. citeturn41search20turn24search1turn25search0

### Corrupciones sintéticas, augmentación y robustez

La literatura sí respalda el uso de **corrupciones comunes** para estudiar robustez. Hendrycks y Dietterich consolidaron ImageNet-C/ImageNet-P como benchmarks de corruptions/perturbations, y AugMix mostró que ciertas familias de augmentación pueden mejorar simultáneamente robustez y estimaciones de incertidumbre. También hay apoyo específico para regularizaciones como **Cutout** y **Random Erasing**. citeturn13search9turn12search13turn12search14turn12search7

Por eso, la suite del report —gaussian noise, pixel mask, cutout y blur, tanto en entrenamiento como en evaluación— es coherente con el estado del arte de robustez sintética. Además, sus resultados internos muestran un patrón interesante: E5 mantiene gates relativamente estables en blur y cutout, pero reduce fuertemente el gate en ruido gaussiano severo y pixel masking extremo, lo cual es consistente con su lógica de “intervenir solo cuando la señal parece recuperable”. fileciteturn6file0

La crítica fuerte es ya conocida en la literatura: **la robustez a corruptions sintéticas no se traduce necesariamente a robustez frente a shifts naturales**. Taori et al. encontraron poca transferencia entre técnicas efectivas para shift sintético y desempeño bajo shifts naturales; Recht et al. y otros benchmarks de generalización/test shift llegaron a conclusiones similares; WILDS y ObjectNet fueron creados precisamente porque los datasets clásicos no capturaban bien shifts reales. citeturn13search0turn13search3turn29search3turn29search8

Por eso, metodológicamente, la suite actual debe interpretarse como **evidencia de robustez sintética**, no de robustez operativa general. La alternativa recomendada es complementar con una segunda capa de validación: si no hay un dataset floral externo compatible, al menos usar **familias de corrución no vistas en entrenamiento**, y, si el proyecto crece, un segundo dataset botánico o un protocolo de shift natural más realista. También convendría comparar la augmentación manual actual con **AugMix** como baseline robusto reconocido. citeturn12search13turn13search0turn29search3turn29search8

### Tabla comparativa de datos, entrenamiento y robustez

| Decisión | Opción actual del report | Evidencia a favor | Evidencia en contra o limitaciones | Alternativa recomendada | Prioridad |
|---|---|---|---|---|---|
| Muestreo y split | Flowers102; concatena `train+val` y redivide; `test` oficial intacto | Maximiza datos en un problema pequeño y fino. citeturn35search1turn21search3 | Reduce comparabilidad y puede aumentar varianza por split. citeturn14search1turn14search7 | Resultado principal con split oficial; CV/repeated split solo para selección | Alta |
| Tamaño muestral | 8,189 imágenes; 102 clases; 40–258 por clase | Dataset legítimo para fine-grained classification. citeturn35search1turn21search3turn35search8 | Para arquitectura novedosa, el tamaño sigue siendo pequeño para conclusiones fuertes sin multi-seed | Añadir repeated runs y, si es posible, segundo dataset del dominio | Alta |
| Entrenamiento | Tres fases con SigReg y pérdida anti-pareidolia | Curriculum learning y regularización latente apoyan la lógica general. citeturn41search14turn41search20turn24search1 | Soporte específico para SIGReg supervisado y esta combinación exacta aún emergente. citeturn25search0turn25search1 | Ablaciones de fases y regularizadores; simplificar si la ganancia no es estable | Alta |
| Robustez | Corrupciones manuales en train/eval | Common corruptions, Cutout y AugMix tienen respaldo fuerte. citeturn13search9turn12search14turn12search13turn12search7 | Robustez sintética no necesariamente generaliza a shifts naturales. citeturn13search0turn13search3turn29search3turn29search8 | Comparar con AugMix y añadir shifts no vistos/naturales | Alta |

## Evaluación, validación, sesgos y ética

### Suite de evaluación y análisis estadístico

El report acierta en un punto importante: **no reduce la evaluación a accuracy limpia**. Su criterio compuesto exige simultáneamente precisión limpia, corrupt accuracy promedio, margen de orden del gate, límite superior de cambios dañinos, baja tasa de pareidolia y control sobre `gate_raw_mean`. En espíritu, esto es correcto: la literatura sobre robustez y selective prediction insiste en que la evaluación en escenarios con riesgo requiere más de una métrica. fileciteturn6file0 citeturn13search9turn39search0turn38search0

El problema es que el report **no completa el salto desde evaluación multicomponente hacia inferencia estadística sólida**. Hoy solo se reportan valores puntuales cargados de artefactos, y la conclusión depende de diferencias relativamente pequeñas entre variantes. La literatura de benchmarking en ML ha mostrado con fuerza que la varianza por semillas, muestreo y tuning puede alterar los rankings aparentes. Del mismo modo, la teoría clásica de comparación de clasificadores recomienda pruebas pareadas y no solo comparación de medias puntuales. citeturn14search1turn14search7turn34search0turn34search7turn34search11

Además, los umbrales de aceptación del report son extraordinariamente específicos (`0.748252`, `0.399889`, `0.006099`, etc.), pero el texto no documenta si fueron definidos ex ante, elegidos por validación, heredados de criterios externos, o ajustados post hoc. Esa opacidad limita la interpretabilidad metodológica del criterio. Si fueron calibrados usando varias iteraciones sobre el mismo benchmark, el riesgo de “test set overfitting metodológico” aumenta. fileciteturn6file0

La mejora aquí es muy concreta y de alto impacto: reportar **media ± desviación estándar sobre varias semillas**; añadir **intervalos de confianza bootstrap** para métricas primarias; usar **McNemar** para comparar E5 contra las variantes más cercanas sobre el mismo conjunto de test; y complementar el criterio propio con métricas estándar como **ECE**, **NLL**, **Brier**, **risk-coverage / AURC**, y **AUROC/AUPR** si el gate se usa como detector de riesgo/OOD. citeturn14search1turn34search0turn34search11turn39search0turn38search0

### Reproducibilidad

El reporte sí contiene elementos positivos de reproducibilidad: fija semilla 42, documenta que la libreta puede cargar checkpoint y artefactos finales, ejecuta un sanity check del forward, y deja explícito que por defecto actúa como documento reproducible de inspección. Eso está bien y se alinea parcialmente con las recomendaciones del checklist de reproducibilidad en ML. fileciteturn6file0 citeturn14search0turn14search7

Pero esa reproducibilidad es más bien **de inspección de artefactos**, no necesariamente de rerun completo. El hecho de que `RUN_FULL_EVAL=False` y `RUN_TRAINING=False` por defecto, más la exigencia estricta de GPU, implica que el tercero verifica el estado guardado más fácilmente de lo que reproduce toda la trayectoria experimental. Eso no invalida el resultado, pero sí lo vuelve más dependiente del entorno original de ejecución. fileciteturn6file0

A nivel de technical report, la solución es conocida: añadir una **tabla de entorno experimental** con versiones de librerías, hash del código, hardware exacto, tiempo de entrenamiento, política de selección de checkpoint, criterios de early stopping si existieron, y scripts para regenerar no solo el checkpoint sino también los CSV agregados y, de ser posible, las predicciones por muestra. citeturn14search0turn14search7

### Control de sesgos y ética

El report tiene un mérito poco común: incorpora un control explícito de sesgo funcional bajo la forma de una **pérdida anti-pareidolia** y un gate que intenta cerrar la memoria cuando cae la familiaridad o sube el riesgo OOD. En términos de seguridad funcional, esto es una forma genuina de control de daño: no solo busca acertar más, sino “inventar menos” cuando la señal es dudosa. fileciteturn6file0

Sin embargo, desde una perspectiva más amplia de ética y gobernanza, el documento queda corto. La literatura sobre **Datasheets for Datasets** y **Model Cards** recomienda documentar motivación, composición, procedencia, usos permitidos/no permitidos, limitaciones y condiciones de evaluación del dataset y del modelo. UNESCO y recursos oficiales en español han reforzado la necesidad de transparencia, trazabilidad y declaración de riesgos. citeturn17search2turn16search1turn18search1turn18search2

En este caso, los riesgos éticos no son principalmente demográficos —porque no es un dataset humano— sino de **proveniencia y generalización**: Flowers102 representa flores comunes del Reino Unido y no debería presentarse implícitamente como proxy universal para identificación botánica real en condiciones abiertas; tampoco el modelo debería sugerirse para decisiones de alto impacto sin validación externa. Esa limitación del dominio debe declararse de forma expresa. citeturn35search1turn21search3turn18search1turn17search2

### Tabla comparativa de evaluación, validación, sesgos y ética

| Decisión | Opción actual del report | Evidencia a favor | Evidencia en contra o limitaciones | Alternativa recomendada | Prioridad |
|---|---|---|---|---|---|
| Métrica principal | Criterio compuesto de seguridad y robustez | Mejor que accuracy única para sistemas con abstención/intervención. citeturn39search0turn38search0turn13search9 | Umbrales muy específicos y sin justificación formal en el texto. fileciteturn6file0 | Mantener criterio propio, pero añadir métricas estándar y racionalidad explícita | Alta |
| Validación estadística | Una corrida/artefactos cargados; valores puntuales | Útil para inspección reproducible. fileciteturn6file0 | Sin multi-seed, CI ni pruebas estadísticas, la inferencia comparativa es débil. citeturn14search1turn34search0turn34search11 | 5 semillas, bootstrap 95%, McNemar, tablas de varianza | Muy alta |
| Reproducibilidad | seed=42, checkpoints, forward sanity check | Parcialmente alineado con checklist ML. citeturn14search0turn14search7 | Reproducibilidad más de inspección que de rerun integral; faltan hashes/versiones/entorno | Añadir tabla de entorno, scripts, predicciones por muestra | Alta |
| Sesgo y ética | Anti-pareidolia y OOD prior como control funcional | Buena intuición de seguridad interna. fileciteturn6file0 | Sin datasheet/model card ni límites de uso; sin documentación de procedencia/impacto | Datasheet, model card, intended use / out-of-scope, riesgos y fallos | Alta |

## Recomendaciones priorizadas

La siguiente secuencia de mejora maximizaría el valor científico del technical report sin obligar a abandonar la idea central del modelo.

```mermaid
flowchart TD
    A[Documentar datos y objetivos] --> B[Corregir protocolo de validación]
    B --> C[Ablaciones del backbone y del gate]
    C --> D[Calibración y OOD con métricas estándar]
    D --> E[Shift externo o no visto]
    E --> F[Versión final del report]
```

**Primera prioridad: reforzar la validez inferencial.** El report debería dejar de sostenerse sobre una sola tabla de resultados y pasar a un protocolo con **múltiples semillas** y **intervalos de confianza**. Recomiendo cinco corridas independientes como mínimo y, sobre el test compartido, **McNemar** para las comparaciones clave entre E5, `DeMemteAttractor` base y la mejor variante alternativa. Eso permitiría distinguir mejoras reales de oscilaciones debidas al azar experimental. citeturn14search1turn34search0turn34search11

**Segunda prioridad: restaurar comparabilidad del benchmark.** El resultado principal debería reportarse con el **split oficial** de Flowers102. Si se mantiene la estrategia de concatenar `train+val` y redividir, esa vía debe moverse a un apéndice de “desarrollo interno” o “model selection setting”. La versión final para publicación debería separar claramente: benchmark comparable, tuning interno y refit final. citeturn35search1turn21search3turn14search1

**Tercera prioridad: ablationes estructurales obligatorias.** Propongo cuatro ablationes mínimas y muy informativas:  
i) backbone congelado vs descongelado parcial;  
ii) VQ + atractor vs atractor sin VQ vs backbone puro;  
iii) gate completo vs gate sin OOD vs gate sin familiaridad;  
iv) pérdida anti-pareidolia `on/off`.  
Estas ablationes son necesarias porque hoy el reporte concluye sobre una combinación compleja de mecanismos sin aislar su contribución marginal. citeturn19search0turn31search1turn32search1turn27search6

**Cuarta prioridad: calibración y OOD con estándares más fuertes.** El gate actual puede conservarse, pero debería compararse con una implementación basada en **deep ensembles** y un score de distancia tipo **Mahalanobis**, y reportar además **ECE**, **NLL**, **Brier** y curvas **risk-coverage**. Si el proyecto busca un lenguaje de seguridad más formal, la ruta más fuerte es un envoltorio de **conformal prediction** sobre la decisión final o sobre el rechazo/intervención. citeturn33search1turn39search2turn39search0turn28search1turn38search0

**Quinta prioridad: ampliar la robustez más allá de corruptions sintéticas.** El modelo ya muestra un patrón interesante dentro de la suite actual, pero el propio reporte evidencia que, en E5, la accuracy bajo **gaussian noise 1.50** cae a **0.0504**, mientras que blur y cutout conservan bastante más desempeño. Ese patrón es informativo, pero también sugiere robustez muy dependiente del tipo de degradación. Recomiendo añadir al menos una familia de shift no vista en entrenamiento y, de ser posible, una validación en un segundo conjunto del dominio floral. fileciteturn6file0 citeturn13search0turn29search3

**Sexta prioridad: documentar el sistema como artefacto científico y no solo como notebook ganador.** El technical report mejoraría de forma sustancial con un **datasheet del dataset usado**, una **model card** del modelo final, una tabla de entorno experimental, y una sección explícita de “usos previstos / no previstos”. En español, además, conviene alinear esa documentación con marcos oficiales de ética y gobernanza de IA. citeturn17search2turn16search1turn18search1turn18search2

## Preguntas abiertas y limitaciones

El análisis anterior está bien fundamentado, pero no puede resolver por completo varios puntos porque el technical report no los explicita.

El primero es **cómo se definieron exactamente los umbrales de aceptación estricta**. El texto los reporta con mucha precisión numérica, pero no documenta si provienen de una validación separada, de tuning iterativo, de criterios previos o de selección post hoc. Esa trazabilidad es crucial para juzgar si el criterio es una especificación operativa o una regla adaptada al experimento ya visto. fileciteturn6file0

El segundo es la falta de **detalle de optimización**: no quedan claros, en el texto entregado, el optimizador exacto, epochs, batch size, ni el protocolo completo de selección de checkpoints. Sin esos elementos, algunas recomendaciones —por ejemplo sobre simplificar o no el régimen en tres fases— deben mantenerse como recomendaciones de fortalecimiento, no como correcciones definitivas. fileciteturn6file0

El tercero es que **la evidencia más específica sobre SIGReg** todavía es reciente y en parte pre-publicación. Eso no elimina su valor experimental, pero sí obliga a que el technical report sea cuidadoso al reclamar justificación teórica estable: aquí la formulación adecuada es “evidencia emergente y prometedora”, no “consenso metodológico consolidado”. citeturn25search0turn25search1turn24search1

El cuarto es que **no se observaron métricas explícitas de utilización del codebook** en el report. Dada la literatura reciente sobre colapso en VQ, esta omisión limita la posibilidad de evaluar si la memoria discreta está funcionando de la forma deseada o solo como un cuello de botella parcialmente subutilizado. citeturn40search0turn40search9

## Referencias seleccionadas

### Transfer learning y backbone

He, Zhang, Ren y Sun, *Deep Residual Learning for Image Recognition* (CVPR 2016). citeturn36search1

Kornblith, Shlens y Le, *Do Better ImageNet Models Transfer Better?* (CVPR 2019). citeturn19search0

Ge y Yu, *Borrowing Treasures from the Wealthy: Deep Transfer Learning through Selective Joint Fine-Tuning* (CVPR 2017), con resultados explícitos sobre Oxford Flowers 102. citeturn31search1

Guo et al., *SpotTune: Transfer Learning through Adaptive Fine-Tuning* (CVPR 2019). citeturn32search1

Dhillon et al., *A Baseline for Few-Shot Image Classification* (ICLR 2020). citeturn21search10

### Memoria, cuantización y denoising

van den Oord, Vinyals y Kavukcuoglu, *Neural Discrete Representation Learning* (VQ-VAE, 2017). citeturn10search4

Ramsauer et al., *Hopfield Networks is All You Need* (2020). citeturn23search0

Vincent et al., *Extracting and Composing Robust Features with Denoising Autoencoders* (2008). citeturn22search19

Alonso et al., *A sparse quantized Hopfield network for online-continual associative memory* (Nature Communications, 2024). citeturn22search9

Zhao et al., *Representation Collapsing Problems in Vector Quantization* (2024), y Lu et al., *Rethinking Codebook Collapse in Vector Quantization* (2026) para limitaciones de VQ. citeturn40search9turn40search0

### Gate, incertidumbre, calibración y OOD

Geifman y El-Yaniv, *Selective Classification for Deep Neural Networks* (NeurIPS 2017). citeturn39search0

Lakshminarayanan, Pritzel y Blundell, *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles* (NeurIPS 2017). citeturn33search1

Ovadia et al., *Can You Trust Your Model’s Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift* (NeurIPS 2019). citeturn38search0

Lee et al., *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks* (NeurIPS 2018). citeturn39search2

Angelopoulos y Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* (2021). citeturn28search1

Zhou et al., *Rethinking Reconstruction Autoencoder-Based Out-of-Distribution Detection* (CVPR 2022), y Bouman y Heskes, *Autoencoders for Anomaly Detection are Unreliable* (2025) para críticas a señales tipo reconstrucción. citeturn27search6turn27search2

### Entrenamiento y robustez

Bengio et al., *Curriculum Learning* (ICML 2009). citeturn41search14

Soviany et al., *Curriculum Learning: A Survey* (IJCV 2022). citeturn41search20

Zhu et al., *Variance-Covariance Regularization Improves Representation Learning* (2023). citeturn24search1

Akbar, *Weak-SIGReg: Covariance Regularization for Stable Deep Learning* (2026), y Balestriero y LeCun, *LeJEPA* (2025). citeturn25search0turn25search1

Hendrycks y Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations* (ICLR 2019); Hendrycks et al., *AugMix* (ICLR 2020); DeVries y Taylor, *Cutout* (2017); Zhong et al., *Random Erasing Data Augmentation* (AAAI 2020). citeturn13search9turn12search13turn12search14turn12search7

Taori et al., *Measuring Robustness to Natural Distribution Shifts in Image Classification* (NeurIPS 2020); Koh et al., *WILDS* (ICML 2021); Barbu et al., *ObjectNet*; Hendrycks et al., *Natural Adversarial Examples* (ImageNet-A/O). citeturn13search0turn29search3turn29search8turn29search7

### Evaluación, reproducibilidad, documentación y ética

Pineau et al., *Improving Reproducibility in Machine Learning Research* (JMLR 2021) y *The Machine Learning Reproducibility Checklist*. citeturn14search7turn14search0

Bouthillier et al., *Accounting for Variance in Machine Learning Benchmarks* (MLSys 2021). citeturn14search1

Dietterich, *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms* (1998), y Demšar, *Statistical Comparisons of Classifiers over Multiple Data Sets* (JMLR 2006). citeturn34search0turn34search7

Gebru et al., *Datasheets for Datasets* (CACM 2021). citeturn17search2

Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019). citeturn16search1

UNESCO, *Recomendación sobre la Ética de la Inteligencia Artificial*; datos.gob.es, *Documentación de datos: Datasheets for datasets*. citeturn18search1turn18search2

### Dataset específico

Oxford VGG, *102 Category Flower Dataset*; `torchvision.datasets.Flowers102`; Nilsback y Zisserman, *Automated Flower Classification over a Large Number of Classes* (2008). citeturn35search1turn21search3turn35search8