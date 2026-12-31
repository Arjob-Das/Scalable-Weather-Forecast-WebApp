# syntax=docker/dockerfile:1.4

# Stage 1: Build the application (uses repo Maven Wrapper to stay in sync with CI)
FROM eclipse-temurin:21-jdk-alpine AS build
ARG MVN_THREADS=1
WORKDIR /app
COPY mvnw pom.xml ./
COPY .mvn .mvn
RUN --mount=type=cache,target=/root/.m2 \
    sed -i 's/\r$//' mvnw && chmod +x mvnw && ./mvnw dependency:go-offline -B
COPY src ./src
RUN --mount=type=cache,target=/root/.m2 \
    ./mvnw clean package -DskipTests -T ${MVN_THREADS} -B

# Stage 2: Run the application as non-root user
FROM eclipse-temurin:21-jre-alpine
RUN addgroup -S -g 10001 appgroup && adduser -S -u 10001 -G appgroup appuser
WORKDIR /app
COPY --from=build --chown=appuser:appgroup /app/target/backend-0.0.1-SNAPSHOT.jar app.jar
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["java", "-jar", "app.jar"]
