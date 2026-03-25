---
# 🧠 Conceptos clave (explicación didáctica)

Esta sección conecta directamente los conceptos teóricos con cómo se implementan en PyTorch en este proyecto.

## 1. Neurona

Una neurona toma entradas, las multiplica por pesos, suma un bias y pasa el resultado por una función de activación.

Matemáticamente:

z = w1*x1 + w2*x2 + b

En este proyecto:

```python
self.hidden = nn.Linear(2, 2)
```

Cada salida de `nn.Linear` es una neurona.

---

## 2. Pesos (weights)

Los pesos determinan qué tan importante es cada entrada.

En PyTorch:

```python
model.hidden.weight
```

Si un peso crece, esa variable tiene más influencia en la decisión.

---

## 3. Bias (sesgo)

El bias permite desplazar la función y ajustar mejor la frontera de decisión.

En PyTorch:

```python
model.hidden.bias
```

Es equivalente al intercepto en regresión.

---

## 4. Función de activación

Introduce no linealidad en el modelo.

### ReLU (capa oculta)

```python
self.relu = nn.ReLU()
```

relu(x) = max(0, x)

Permite aprender relaciones no lineales.

### Sigmoid (salida)

```python
self.sigmoid = nn.Sigmoid()
```

Convierte la salida en una probabilidad entre 0 y 1.

---

## 5. Forward pass

Es el flujo de datos desde la entrada hasta la salida.

En este proyecto:

```python
y_hat = model(X)
```

Internamente ejecuta:

```python
hidden -> ReLU -> output -> Sigmoid
```

---

## 6. Función de pérdida (loss)

Mide qué tan mal está el modelo.

En este proyecto:

```python
criterion = nn.BCELoss()
```

Compara la predicción (`y_hat`) con la verdad (`y`).

---

## 7. Backpropagation

Es el proceso de calcular cómo debe cambiar cada peso.

En PyTorch:

```python
loss.backward()
```

Esto calcula automáticamente todos los gradientes.

---

## 8. Actualización de parámetros

Después de calcular gradientes, se actualizan pesos y bias:

```python
optimizer.step()
```

Esto implementa:

param = param - learning_rate \* gradiente

---

## 9. Épocas (epochs)

Una época es una pasada completa por el dataset.

```python
for epoch in range(epochs):
```

Cada iteración mejora el modelo poco a poco.

---

## 10. Limpieza de gradientes

Antes de cada backpropagation se limpian los gradientes:

```python
optimizer.zero_grad()
```

Evita que se acumulen entre épocas.

---

## 11. Interpretación general

El modelo aprende una función que separa:

- personas fitness
- personas no fitness

Basado en:

- horas de ejercicio
- consumo de proteína

No memoriza datos, sino que aprende patrones.

---

# 🧠 Insight clave

Una red neuronal en PyTorch es simplemente:

- capas lineales (pesos + bias)
- funciones de activación
- una función de pérdida
- un algoritmo de optimización

Todo lo demás (gradientes, derivadas, backpropagation) lo maneja automáticamente PyTorch.

---

Este README está diseñado para conectar teoría y práctica de forma directa.
