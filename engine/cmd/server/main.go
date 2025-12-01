package main

import (
	"fmt"
	"github.com/alkosmas92/Latent-Vector-Search-Engine/engine/pkg/search"
	"github.com/alkosmas92/Latent-Vector-Search-Engine/engine/pkg/vector"
)

func main() {
	fmt.Println("--- Loading Data ---")
	dataset, _, _ := vector.LoadVectors("encoder_pf.dat")
	queries, _, _ := vector.LoadVectors("encoder_qf.dat")
	
	fmt.Println("--- Starting Sequential Search ---")
	results := search.LinearSearch(dataset, queries)
	
	fmt.Printf("Done. Processed %d queries.\n", len(results))
}