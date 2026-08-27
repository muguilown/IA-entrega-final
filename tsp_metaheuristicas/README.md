# TSP com ACO e PSO

Estrutura sugerida:

tsp_metaheuristicas/
├── main.py
├── aco.py
├── pso.py
├── tsp_utils.py
└── datasets/
    ├── bayg29.tsp
    ├── a280.tsp
    ├── d493.tsp
    └── ali535.tsp

## Executar

```bash
python main.py
```

O programa:
1. pede o nome do arquivo `.tsp`;
2. lê automaticamente EUC_2D, GEO ou EXPLICIT;
3. calcula um baseline aleatório;
4. permite escolher ACO, PSO ou os dois;
5. solicita os hiperparâmetros;
6. mostra custo, melhoria e tempo;
7. gera gráficos quando houver coordenadas.

Os valores entre colchetes são os padrões. Basta pressionar Enter para aceitá-los.
