# syntax=docker/dockerfile:1.4

# Stage 1: Build the Spring Boot application with cached Maven repository
FROM maven:3.10.2-eclipse-temurin-27 AS build
ARG MVN_THREADS=1
WORKDIR /app

COPY pom.xml .
RUN --mount=type=cache,target=/root/.m2 \
    mvn dependency:go-offline -B

COPY src ./src
RUN --mount=type=cache,target=/root/.m2 \
    mvn clean package -DskipTests -T ${MVN_THREADS} -B

# Stage 2: Minimal non-root JRE runtime image
FROM eclipse-temurin:21-jre-alpine
RUN addgroup -S -g 10001 appgroup && adduser -S -u 10001 -G appgroup appuser
WORKDIR /app
COPY --from=build --chown=appuser:appgroup /app/target/backend-0.0.1-SNAPSHOT.jar app.jar
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["java", "-jar", "app.jar"]
