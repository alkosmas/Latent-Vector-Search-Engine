package search

import (
	"math"
	"time"
	"github.com/alkosmas92/Latent-Vector-Search-Engine/engine/pkg/vector"
)

type Result struct {
	QueryID       int
	NearestID     int
	Distance      float64
	ExecutionTime time.Duration
}

func EuclideanDistance(v1, v2 []float64) float64 {
	var sum float64
	for i := range v1 {
		diff := v1[i] - v2[i]
		sum += diff * diff
	}
	return math.Sqrt(sum)
}

// LinearSearch: Simple sequential scan (Slow but correct)
func LinearSearch(dataset []vector.Vector, queries []vector.Vector) []Result {
	results := make([]Result, len(queries))
	
	for i, query := range queries {
		startTime := time.Now()
		minDist := math.MaxFloat64
		nearestID := -1

		for _, point := range dataset {
			if len(point.Data) != len(query.Data) { continue }
			dist := EuclideanDistance(query.Data, point.Data)
			if dist < minDist {
				minDist = dist
				nearestID = point.ID
			}
		}
		results[i] = Result{
			QueryID: idx, 
			NearestID: nearestID, 
			Distance: minDist, 
			ExecutionTime: time.Since(startTime),
		}
	}
	return results
}